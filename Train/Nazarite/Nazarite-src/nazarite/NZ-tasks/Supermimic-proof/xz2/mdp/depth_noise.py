# Copyright (c) 2026-2027 zh
"""内容：实现对齐 proof-loco@2cc6875 与 LocoLab@6366ab7 的 6 级 GPU 深度预处理与 OOD 破坏管线。"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

CORRUPTION_MODES = (
    "full_frame_mask",
    "random_depth_noise",
    "artifact_patch",
    "random_stripe",
    "sparkle",
)


class DepthNoisePipeline:
    """纯 GPU 向量化 6 级深度流水线：裁边→模糊→稀疏伪影→归一→侧边盲带→OOD 破坏。

    同步维护每环境的侧边遮挡与 OOD 突发状态，输出与当前帧严格对齐的 `valid_mask` [N, 1]。
    """

    def __init__(
        self,
        noise_cfg,
        corruption_cfg,
        num_envs: int,
        device: torch.device,
        *,
        play: bool = False,
    ):
        self.noise_cfg = noise_cfg
        self.corruption_cfg = corruption_cfg
        self.num_envs = num_envs
        self.device = device
        self.play = play
        self.override_corruption_mode: int | None = None

        # 高斯核与稀疏伪影模板缓存。
        radius = noise_cfg.blur_kernel // 2
        coords = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
        weights = torch.exp(-0.5 * (coords / noise_cfg.blur_sigma).square())
        self._blur_weights_1d = weights / weights.sum()
        kernel = torch.outer(weights, weights)
        self._blur_kernel = (
            (kernel / kernel.sum())
            .view(1, 1, noise_cfg.blur_kernel, noise_cfg.blur_kernel)
            .contiguous()
        )
        self._artifact_source = torch.zeros(
            (1, 1, 25, 25), device=device, dtype=torch.float32
        )
        self._artifact_source[:, :, 1:24, 1:24] = 1.0
        self._grid_cache: dict[tuple[int, int], tuple[Tensor, Tensor, Tensor]] = {}

        # 第 5 级：侧边盲带遮挡状态（不触发 invalid_mask）。
        self._side_names = tuple(noise_cfg.side_mask_sides)
        self._side_widths = {
            side: torch.zeros(num_envs, dtype=torch.long, device=device)
            for side in ("top", "bottom", "left", "right")
        }
        self._side_values = torch.zeros(num_envs, dtype=torch.float32, device=device)
        self._side_remaining = torch.zeros(num_envs, dtype=torch.long, device=device)
        self._side_value_choices = torch.tensor(
            noise_cfg.side_mask_values, dtype=torch.float32, device=device
        )
        self._sparse_value_choices = torch.tensor(
            noise_cfg.sparse_artifact_values, dtype=torch.float32, device=device
        )

        # 第 6 级：OOD 深度破坏状态（仅在非跑酷地形启用）。
        probs = torch.tensor(
            (
                corruption_cfg.full_frame_prob,
                corruption_cfg.strong_noise_prob,
                corruption_cfg.strong_artifact_prob,
                corruption_cfg.stripe_prob,
                corruption_cfg.sparkle_prob,
            ),
            dtype=torch.float32,
            device=device,
        )
        self._enabled_modes = tuple(i for i, p in enumerate(probs.tolist()) if p > 0.0)
        if self._enabled_modes:
            self._mode_cdf = (probs / probs.sum()).cumsum(dim=0)
            self._mode_cdf[self._enabled_modes[-1] :] = 1.0
        else:
            self._mode_cdf = torch.ones_like(probs)
        self._full_frame_choices = torch.tensor(
            corruption_cfg.full_frame_values, dtype=torch.float32, device=device
        )
        self._strong_artifact_choices = torch.tensor(
            corruption_cfg.strong_artifact_values, dtype=torch.float32, device=device
        )
        self.enabled_env_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.remaining_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.corruption_modes = torch.full(
            (num_envs,), -1, dtype=torch.long, device=device
        )
        self.invalid_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def set_enabled_env_mask(self, mask: Tensor) -> None:
        self.enabled_env_mask.copy_(mask.to(device=self.device, dtype=torch.bool))
        self.remaining_steps.copy_(
            torch.where(self.enabled_env_mask, self.remaining_steps, 0)
        )
        self.invalid_mask.copy_(
            torch.where(self.enabled_env_mask, self.invalid_mask, False)
        )
        self.corruption_modes.copy_(
            torch.where(self.enabled_env_mask, self.corruption_modes, -1)
        )

    def reset(self, env_ids: Tensor) -> None:
        self._side_remaining[env_ids] = 0
        for widths in self._side_widths.values():
            widths[env_ids] = 0
        self.remaining_steps[env_ids] = 0
        self.invalid_mask[env_ids] = False
        self.corruption_modes[env_ids] = -1

    def _grids(self, height: int, width: int) -> tuple[Tensor, Tensor, Tensor]:
        key = (height, width)
        if key not in self._grid_cache:
            norm_grid = torch.zeros(
                (1, height, width, 2), device=self.device, dtype=torch.float32
            )
            norm_grid[..., 0] = torch.linspace(
                -1.0, 1.0, width, device=self.device
            ).view(1, 1, width)
            norm_grid[..., 1] = torch.linspace(
                -1.0, 1.0, height, device=self.device
            ).view(1, height, 1)
            rows = torch.arange(height, device=self.device, dtype=torch.long).view(
                1, height, 1
            )
            cols = torch.arange(width, device=self.device, dtype=torch.long).view(
                1, 1, width
            )
            self._grid_cache[key] = (norm_grid, rows, cols)
        return self._grid_cache[key]

    # ---------- 6 级流水线主入口 ----------

    def __call__(
        self, depth_m: Tensor, env_ids: Tensor, *, apply_stochastic: bool = True
    ) -> tuple[Tensor, Tensor]:
        """输入原始平面深度 [M, H_raw, W_raw]（米），返回归一化图 [M, H, W] 与有效掩码 [M, 1]。"""
        cfg = self.noise_cfg
        top, bottom, left, right = cfg.crop
        # 1. 裁边（27x48 -> 23x44）
        data = depth_m[
            :, top : depth_m.shape[1] - bottom, left : depth_m.shape[2] - right
        ]
        # 2. 3x3 高斯模糊（reflect 填充）
        pad = cfg.blur_kernel // 2
        if data.shape[0] == self.num_envs:
            blurred = F.conv2d(
                F.pad(data.unsqueeze(1), (pad, pad, pad, pad), mode="reflect"),
                self._blur_kernel,
            ).squeeze(1)
        else:
            padded = F.pad(
                data.unsqueeze(1), (pad, pad, pad, pad), mode="reflect"
            ).squeeze(1)
            width = data.shape[2]
            horizontal = sum(
                self._blur_weights_1d[i] * padded[:, :, i : i + width]
                for i in range(cfg.blur_kernel)
            )
            height = data.shape[1]
            blurred = sum(
                self._blur_weights_1d[i] * horizontal[:, i : i + height]
                for i in range(cfg.blur_kernel)
            )
        # 3. 稀疏小块伪影（仅训练/启用随机噪声时施加，与 proof-loco 在归一化前顺序一致）
        if apply_stochastic and not self.play and cfg.sparse_artifact_prob > 0.0:
            blurred = self._apply_sparse_artifacts(blurred)
        # 4. 截断并线性归一化到 [0, 1]
        d_min, d_max = cfg.depth_range
        normalized = (blurred.clamp(d_min, d_max) - d_min) / (d_max - d_min)
        # 5. 随机侧边盲带遮挡（不置 invalid_mask）
        if apply_stochastic and not self.play and cfg.side_mask_start_prob > 0.0:
            normalized = self._apply_side_masking(normalized, env_ids)
        # 6. OOD 深度破坏（训练按非跑酷掩码触发；播放/评估支持手动指定破坏模式）
        if self.override_corruption_mode is not None:
            active = torch.ones(env_ids.shape[0], dtype=torch.bool, device=self.device)
            modes = torch.full(
                (env_ids.shape[0],),
                self.override_corruption_mode,
                dtype=torch.long,
                device=self.device,
            )
            self._paint_corruption(
                normalized, active, modes, (self.override_corruption_mode,)
            )
            self.invalid_mask[env_ids] = True
            return normalized, torch.zeros(
                (env_ids.shape[0], 1), dtype=torch.float32, device=self.device
            )
        if (
            apply_stochastic
            and not self.play
            and self.corruption_cfg.enabled
            and self._enabled_modes
        ):
            valid_mask = self._apply_corruption_bursts(normalized, env_ids)
            return normalized, valid_mask
        self.invalid_mask[env_ids] = False
        return normalized, torch.ones(
            (env_ids.shape[0], 1), dtype=torch.float32, device=self.device
        )

    # ---------- 各噪声与破坏子阶段 ----------

    def _apply_sparse_artifacts(self, data: Tensor) -> Tensor:
        n, height, width = data.shape
        seeds = (
            torch.rand((n, height, width), device=self.device)
            < self.noise_cfg.sparse_artifact_prob
        ) & (data > 0.0)
        coords = seeds.nonzero().float()
        if coords.shape[0] == 0:
            return data
        mean, std = self.noise_cfg.sparse_artifact_size
        count = coords.shape[0]
        h_size = (mean + torch.randn(count, device=self.device) * std).clamp(
            1.0, float(height)
        )
        w_size = (mean + torch.randn(count, device=self.device) * std).clamp(
            1.0, float(width)
        )
        top = (coords[:, 1] - 0.5 * h_size).clamp(0.0, float(height))[:, None, None]
        bottom = (coords[:, 1] + 0.5 * h_size).clamp(0.0, float(height))[:, None, None]
        left = (coords[:, 2] - 0.5 * w_size).clamp(0.0, float(width))[:, None, None]
        right = (coords[:, 2] + 0.5 * w_size).clamp(0.0, float(width))[:, None, None]

        norm_grid, _, _ = self._grids(height, width)
        grid = norm_grid.expand(count, -1, -1, -1).clone()
        grid[..., 0] = (grid[..., 0] * width + width - right - left) / (right - left)
        grid[..., 1] = (grid[..., 1] * height + height - bottom - top) / (bottom - top)
        patches = F.grid_sample(
            self._artifact_source.expand(count, -1, -1, -1),
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        ).squeeze(1)

        batch_ids = coords[:, 0].long()
        unique_ids, inverse = torch.unique(batch_ids, return_inverse=True)
        raw_masks = torch.zeros(
            (unique_ids.numel(), height, width), device=self.device, dtype=torch.float32
        )
        raw_masks.index_add_(0, inverse, patches)
        final_masks = raw_masks.clamp(0.0, 1.0)
        vals = self._sparse_value_choices[
            torch.randint(
                0, self._sparse_value_choices.numel(), (count,), device=self.device
            )
        ]
        weighted_vals = torch.zeros_like(raw_masks)
        weighted_vals.index_add_(0, inverse, patches * vals[:, None, None])
        has_mask = raw_masks > 0.0
        art_vals = torch.where(
            has_mask, weighted_vals / torch.where(has_mask, raw_masks, 1.0), 0.0
        )
        data[unique_ids] = (
            data[unique_ids] * (1.0 - final_masks) + final_masks * art_vals
        )
        return data

    def _apply_side_masking(self, data: Tensor, env_ids: Tensor) -> Tensor:
        cfg = self.noise_cfg
        idle = self._side_remaining[env_ids] == 0
        starts = env_ids[
            idle
            & (
                torch.rand(env_ids.shape[0], device=self.device)
                < cfg.side_mask_start_prob
            )
        ]
        if starts.numel() > 0:
            for widths in self._side_widths.values():
                widths[starts] = 0
            side_choice = torch.randint(
                0, len(self._side_names), (starts.numel(),), device=self.device
            )
            val_idx = torch.randint(
                0,
                self._side_value_choices.numel(),
                (starts.numel(),),
                device=self.device,
            )
            self._side_values[starts] = self._side_value_choices[val_idx]
            w_lo, w_hi = cfg.side_mask_width
            for idx, side in enumerate(self._side_names):
                sampled = torch.randint(
                    w_lo, w_hi + 1, (starts.numel(),), device=self.device
                )
                self._side_widths[side][starts] = sampled * (side_choice == idx)
            d_lo, d_hi = cfg.side_mask_duration
            self._side_remaining[starts] = torch.randint(
                d_lo, d_hi + 1, (starts.numel(),), device=self.device
            )

        active = self._side_remaining[env_ids] > 0
        height, width = data.shape[1], data.shape[2]
        _, rows, cols = self._grids(height, width)
        top = self._side_widths["top"][env_ids].clamp(max=height).view(-1, 1, 1)
        bottom = self._side_widths["bottom"][env_ids].clamp(max=height).view(-1, 1, 1)
        left = self._side_widths["left"][env_ids].clamp(max=width).view(-1, 1, 1)
        right = self._side_widths["right"][env_ids].clamp(max=width).view(-1, 1, 1)
        border = (
            (rows < top)
            | (rows >= height - bottom)
            | (cols < left)
            | (cols >= width - right)
        )
        masked = torch.where(
            border & active.view(-1, 1, 1),
            self._side_values[env_ids].view(-1, 1, 1),
            data,
        )
        self._side_remaining[env_ids] = (
            self._side_remaining[env_ids] - active.long()
        ).clamp_min(0)
        return masked

    def _apply_corruption_bursts(self, data: Tensor, env_ids: Tensor) -> Tensor:
        cfg = self.corruption_cfg
        enabled = self.enabled_env_mask[env_ids]
        remaining = self.remaining_steps[env_ids]
        starts = (
            enabled
            & (remaining <= 0)
            & (torch.rand(env_ids.shape[0], device=self.device) < cfg.start_prob)
        )
        d_lo, d_hi = cfg.duration_range
        durations = torch.randint(
            d_lo, d_hi + 1, (env_ids.shape[0],), device=self.device, dtype=torch.long
        )
        sampled_modes = torch.bucketize(
            torch.rand(env_ids.shape[0], device=self.device), self._mode_cdf, right=True
        )
        remaining = torch.where(starts, durations, remaining)
        modes = torch.where(starts, sampled_modes, self.corruption_modes[env_ids])

        active = enabled & (remaining > 0)
        self.invalid_mask[env_ids] = active
        active_ids = active.nonzero().flatten()
        if active_ids.numel() > 0:
            selected = data[active_ids]
            self._paint_corruption(
                selected, active[active_ids], modes[active_ids], self._enabled_modes
            )
            data[active_ids] = selected

        next_remaining = torch.where(enabled, (remaining - 1).clamp_min(0), 0)
        self.remaining_steps[env_ids] = next_remaining
        self.corruption_modes[env_ids] = torch.where(next_remaining <= 0, -1, modes)
        return (~active).float().unsqueeze(-1)

    def _paint_corruption(
        self,
        data: Tensor,
        active: Tensor,
        modes: Tensor,
        enabled_modes: tuple[int, ...],
    ) -> None:
        cfg = self.corruption_cfg
        n, height, width = data.shape
        _, rows, cols = self._grids(height, width)
        for mode_id in enabled_modes:
            mask = active & (modes == mode_id)
            if mode_id == 0:
                idx = torch.randint(
                    0, self._full_frame_choices.numel(), (n,), device=self.device
                )
                fill = self._full_frame_choices[idx].view(n, 1, 1)
                data.copy_(torch.where(mask.view(n, 1, 1), fill, data))
            elif mode_id == 1:
                std_lo, std_hi = cfg.strong_noise_std
                std = torch.empty((n, 1, 1), device=self.device).uniform_(
                    std_lo, std_hi
                )
                noisy = (data + torch.randn_like(data) * std).clamp(0.0, 1.0)
                data.copy_(torch.where(mask.view(n, 1, 1), noisy, data))
            elif mode_id == 2:
                max_blocks = cfg.strong_artifact_max_blocks
                count_mean = min(
                    cfg.strong_artifact_prob_px * height * width, 0.5 * (max_blocks + 1)
                )
                counts = (
                    torch.poisson(torch.full((n,), count_mean, device=self.device))
                    .long()
                    .clamp(1, max_blocks)
                )
                mean, std = cfg.strong_artifact_size
                bh = (
                    (mean + torch.randn((max_blocks, n), device=self.device) * std)
                    .round()
                    .long()
                    .clamp(1, height)
                )
                bw = (
                    (mean + torch.randn((max_blocks, n), device=self.device) * std)
                    .round()
                    .long()
                    .clamp(1, width)
                )
                tops = (
                    torch.rand((max_blocks, n), device=self.device) * (height - bh + 1)
                ).long()
                lefts = (
                    torch.rand((max_blocks, n), device=self.device) * (width - bw + 1)
                ).long()
                cids = torch.randint(
                    0,
                    self._strong_artifact_choices.numel(),
                    (max_blocks, n),
                    device=self.device,
                )
                for b in range(max_blocks):
                    rect = (
                        (rows >= tops[b].view(n, 1, 1))
                        & (rows < (tops[b] + bh[b]).view(n, 1, 1))
                        & (cols >= lefts[b].view(n, 1, 1))
                        & (cols < (lefts[b] + bw[b]).view(n, 1, 1))
                    )
                    valid = (mask & (counts > b)).view(n, 1, 1) & rect
                    data.copy_(
                        torch.where(
                            valid,
                            self._strong_artifact_choices[cids[b]].view(n, 1, 1),
                            data,
                        )
                    )
            elif mode_id == 3:
                # 评估用未见模式：随机角度条纹（对齐 LocoLab random_stripe）。
                max_stripes = 5
                counts = torch.randint(2, max_stripes + 1, (n,), device=self.device)
                rf, cf = (
                    rows.float() - 0.5 * (height - 1),
                    cols.float() - 0.5 * (width - 1),
                )
                diag = 0.5 * math.hypot(height, width)
                for s in range(max_stripes):
                    angle = torch.rand((n, 1, 1), device=self.device) * math.pi
                    offset = (
                        2.0 * torch.rand((n, 1, 1), device=self.device) - 1.0
                    ) * diag
                    half_w = (
                        0.5 * torch.randint(1, 5, (n, 1, 1), device=self.device).float()
                    )
                    proj = cf * angle.cos() + rf * angle.sin()
                    stripe = (proj - offset).abs() <= half_w
                    val = torch.rand((n, 1, 1), device=self.device)
                    valid = (mask & (counts > s)).view(n, 1, 1) & stripe
                    data.copy_(torch.where(valid, val, data))
            elif mode_id == 4:
                # 评估用未见模式：反光椭圆斑（对齐 LocoLab sparkle）。
                max_sparkles = 12
                counts = torch.randint(4, max_sparkles + 1, (n,), device=self.device)
                rf, cf = rows.float(), cols.float()
                for s in range(max_sparkles):
                    cy = torch.rand((n, 1, 1), device=self.device) * height
                    cx = torch.rand((n, 1, 1), device=self.device) * width
                    rad = torch.empty((n, 1, 1), device=self.device).uniform_(1.5, 4.0)
                    aspect = torch.empty((n, 1, 1), device=self.device).uniform_(
                        0.6, 1.4
                    )
                    rx, ry = rad * aspect, rad / aspect
                    ell = ((cf - cx) / rx).square() + ((rf - cy) / ry).square() <= 1.0
                    val = self._full_frame_choices[
                        torch.randint(
                            0,
                            self._full_frame_choices.numel(),
                            (n,),
                            device=self.device,
                        )
                    ].view(n, 1, 1)
                    valid = (mask & (counts > s)).view(n, 1, 1) & ell
                    data.copy_(torch.where(valid, val, data))
