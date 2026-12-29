# Copyright (c) 2026-2027 zh
"""内容：支持 PROOF 深度学生的播放、Viser 实时 OOD 破坏交互与离线双 ONNX 导出。"""

from __future__ import annotations

from pathlib import Path

import torch

from ...common.proof_distill import (
    STUDENT_MODEL_ID,
    ProofStudentModelCfg,
    export_student_policy,
)
from ...common.proof_distill.models import ProofEquivariantRssmStudent
from ...common.supermimic.config import SuperMimicConfig
from ...common.supermimic.interfaces import AlgorithmSpec, append_history
from ..config.loading import load_task_config
from ..config.xz2_distill_config import XZ2ProofDistillCfg
from ..mdp.depth_noise import CORRUPTION_MODES
from ..mdp.reference_task import XZ2ReferenceTaskModel
from .deployment import deployment_metadata
from .distill_adapter import XZ2DistillAdapter
from .playback import (
    SuperMimicVideoRecorder,
    _PlaybackCommandManager,
    _PlaybackRewardManager,
)

# ---------- 学生检查点恢复与导出 ----------


def checkpoint_student(checkpoint: dict) -> ProofEquivariantRssmStudent:
    """严格校验并恢复 PROOF 深度学生权重。"""
    if checkpoint["format"] != STUDENT_MODEL_ID:
        raise ValueError(
            f"Incompatible PROOF depth student checkpoint format: {checkpoint['format']}"
        )
    teacher_spec = AlgorithmSpec(**checkpoint["teacher_spec"])
    teacher_algo = SuperMimicConfig(**checkpoint["teacher_config"])
    student_cfg = ProofStudentModelCfg(**checkpoint["student_config"])
    student = ProofEquivariantRssmStudent(
        teacher_spec,
        teacher_algo,
        XZ2ReferenceTaskModel.observation_term_dims,
        XZ2ReferenceTaskModel.actor_symmetry,
        student_cfg,
    )
    student.load_state_dict(checkpoint["student"], strict=True)
    return student.eval().requires_grad_(False)


def export_student_checkpoint(
    checkpoint_path: str | Path,
    directory: str | Path,
    *,
    iteration: int | None = None,
    checkpoint: dict | None = None,
) -> dict[str, Path]:
    """读取学生检查点与同目录 task_config.json，离线导出双拆分与合并 ONNX。"""
    path = Path(checkpoint_path).expanduser().resolve()
    ckpt = (
        torch.load(path, map_location="cpu", weights_only=False)
        if checkpoint is None
        else checkpoint
    )
    student = checkpoint_student(ckpt)
    cfg, _ = load_task_config(
        path.parent / "task_config.json", base_cfg=XZ2ProofDistillCfg()
    )
    step_iter = int(ckpt["iteration"]) if iteration is None else int(iteration)
    metadata = deployment_metadata(cfg)
    del metadata["heightmap"], metadata["exteroceptive_mask"]
    metadata["algorithm"] = "proof_depth_student_s1_m1"
    metadata["observation_semantics"] = (
        "proprioceptive_history_and_dual_frame_depth_10hz"
    )
    metadata["depth_camera"] = cfg.to_dict()["depth_camera"]
    metadata["depth_noise"] = cfg.to_dict()["depth_noise"]
    metadata["depth_corruption_train"] = cfg.to_dict()["depth_corruption"]
    metadata["reference_commit"] = "2cc6875"
    return export_student_policy(
        student,
        Path(directory).expanduser().resolve(),
        iteration=step_iter,
        metadata=metadata,
    )


# ---------- 播放环境与 Viser OOD 破坏交互 ----------


class _PlaybackDistillAdapter(XZ2DistillAdapter):
    """播放时在全地图均匀随机重采样出生地形与等级。"""

    def _set_origins(self, ids):
        self.terrain_curriculum.family_ids[ids] = torch.randint(
            self.map.cols, (ids.numel(),), device=self.device
        )
        self.terrain_curriculum.levels[ids] = torch.randint(
            self.map.rows, (ids.numel(),), device=self.device
        )
        super()._set_origins(ids)


class _DistillCommandAndOodManager(_PlaybackCommandManager):
    """在原有 Viser 速度控制面板下追加 OOD 视觉破坏实时开关，便于观察盲走回退。"""

    def __init__(self, adapter: XZ2DistillAdapter):
        super().__init__(adapter)
        self._ood_dropdown = None
        self._ood_choice = "clean"

    def create_gui(self, server, get_env_idx, on_change=None, request_action=None):
        super().create_gui(
            server, get_env_idx, on_change=on_change, request_action=request_action
        )
        with server.gui.add_folder("PROOF 视觉 OOD 测试"):
            self._ood_dropdown = server.gui.add_dropdown(
                "深度破坏模式",
                options=("clean", *CORRUPTION_MODES),
                initial_value="clean",
            )

    def update(self):
        changed = super().update()
        if (
            self._ood_dropdown is not None
            and self._ood_dropdown.value != self._ood_choice
        ):
            self._ood_choice = self._ood_dropdown.value
            self.adapter.depth_camera.noise_pipeline.override_corruption_mode = (
                None
                if self._ood_choice == "clean"
                else CORRUPTION_MODES.index(self._ood_choice)
            )
            changed = True
        return changed


class ProofDistillPlayEnv:
    """将深度学生环境包装为查看器协议，同步维护本体历史、深度帧与循环/门重置。"""

    def __init__(
        self, adapter: XZ2DistillAdapter, student: ProofEquivariantRssmStudent | None
    ):
        self.adapter = adapter
        self.student = student
        self.command_manager = _DistillCommandAndOodManager(adapter)
        self.reward_manager = _PlaybackRewardManager(adapter)
        self._observation = None
        self._history = None

    def __getattr__(self, name):
        return getattr(self.adapter.raw_env, name)

    @property
    def unwrapped(self):
        return self

    @torch.no_grad()
    def reset(self, *, env_ids=None):
        self._update_commands()
        state = self.adapter.reset(env_ids=env_ids)
        self.reward_manager.reset(state, env_ids)
        self.cfg.viewer.reward_bar_max_terms = len(self.reward_manager.rates)
        frame = self.adapter.task.observe(state, noisy=False)
        length = self.adapter.task.spec.history_length
        if env_ids is None or self._history is None:
            self._observation = frame
            self._history = frame.unsqueeze(1).repeat(1, length, 1)
            if self.student is not None:
                self.student.reset()
        else:
            self._observation[env_ids] = frame[env_ids]
            self._history[env_ids] = frame[env_ids].unsqueeze(1).expand(-1, length, -1)
            if self.student is not None:
                mask = torch.zeros(
                    self.adapter.num_envs, dtype=torch.bool, device=self.adapter.device
                )
                mask[env_ids] = True
                self.student.reset(mask)
        return self.get_observations()

    def _update_commands(self):
        if self.command_manager.update() and self._history is not None:
            self._observation = self.adapter.task.observe(
                self.adapter.get_state(), noisy=False
            )
            self._history[:, -1] = self._observation

    def get_observations(self):
        self._update_commands()
        depth_image, valid_mask = self.adapter.get_depth_observation()
        return {
            "observation": self._observation,
            "history": self._history,
            "depth_image": depth_image,
            "depth_valid_mask": valid_mask,
        }

    @torch.no_grad()
    def step(self, actions):
        self._update_commands()
        before = self.adapter.get_state()
        result = self.adapter.step(actions)
        self.reward_manager.update(before, actions, result)
        frame = self.adapter.task.observe(result.next_state, noisy=False)
        history = append_history(self._history, frame)
        done = result.terminated | result.truncated
        if done.any():
            history[done] = frame[done].unsqueeze(1).expand(-1, history.shape[1], -1)
            if self.student is not None:
                self.student.reset(done)
        self._observation, self._history = frame, history
        return (
            self.get_observations(),
            result.reward,
            result.terminated,
            result.truncated,
            {"final_state": result.final_state},
        )

    def close(self):
        self.adapter.close()


def make_distill_playback_env(
    *,
    checkpoint_file: Path | None = None,
    agent: str = "trained",
    num_envs: int | None = None,
    device: str = "cpu",
    video: bool = False,
    video_length: int = 200,
    video_height: int | None = None,
    video_width: int | None = None,
    no_terminations: bool = False,
):
    """构造深度学生播放环境（支持 Viser 交互 OOD 注入与录像）。"""
    checkpoint = (
        Path(checkpoint_file).expanduser().resolve()
        if checkpoint_file is not None
        else None
    )
    if agent == "trained":
        cfg, _ = load_task_config(
            checkpoint.parent / "task_config.json", base_cfg=XZ2ProofDistillCfg()
        )
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        student = checkpoint_student(ckpt).to(device)
    else:
        cfg = XZ2ProofDistillCfg()
        student = None

    adapter = _PlaybackDistillAdapter(
        cfg,
        device=device,
        play=True,
        num_envs=num_envs if num_envs is not None else 1,
        render_mode="rgb_array" if video else None,
        video_height=video_height,
        video_width=video_width,
        no_terminations=no_terminations,
    )
    env = ProofDistillPlayEnv(adapter, student)
    env.reset()
    dummy_action = {"trained": None, "zero": torch.zeros, "random": torch.rand}[agent]

    @torch.no_grad()
    def policy(observations):
        if student is not None:
            return student(
                observations["history"].flatten(1), observations["depth_image"]
            )
        actions = dummy_action(
            (adapter.num_envs, adapter.task.spec.action_dim), device=adapter.device
        )
        return actions if agent == "zero" else 2.0 * actions - 1.0

    if not video:
        return env, policy
    video_root = checkpoint.parent if checkpoint is not None else Path.cwd()
    recorder = SuperMimicVideoRecorder(
        env,
        video_folder=video_root / "videos" / "play",
        step_trigger=lambda step: step == 0,
        video_length=video_length,
        disable_logger=True,
    )
    print("[INFO] Recording videos during play.")
    return recorder, policy
