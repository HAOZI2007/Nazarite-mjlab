# Copyright (c) 2026-2027 zh
"""内容：导出 PROOF 深度学生的双 ONNX 拆分模型（10 Hz 深度编码＋50 Hz 控制）与合并模型。

参考来源：
    - proof-loco@2cc6875: proof_rl/models/export/student_export.py
"""

from __future__ import annotations

import json
import shutil
from copy import copy, deepcopy
from pathlib import Path

import torch
from torch import Tensor, nn

from .models import ProofEquivariantRssmStudent


class StudentDepthEncoderExport(nn.Module):
    """10 Hz 深度编码导出模块：内部执行水平翻转成对编码，输出拼接特征 [B, 2*C_v]。"""

    def __init__(self, student: ProofEquivariantRssmStudent):
        super().__init__()
        self.depth_encoder = (
            deepcopy(student.depth_encoder).cpu().eval().requires_grad_(False)
        )
        self.image_shape = (
            student.cfg.image_channels,
            student.cfg.image_height,
            student.cfg.image_width,
        )
        self.cnn_latent_dim = student.cnn_latent_dim

    def forward(self, depth_image: Tensor) -> Tensor:
        paired = torch.cat((depth_image, torch.flip(depth_image, dims=(-1,))), dim=0)
        orig, mirr = self.depth_encoder(paired).chunk(2, dim=0)
        return torch.cat((orig, mirr), dim=-1)


class StudentActorExport(nn.Module):
    """50 Hz 控制导出模块：读取 concat(obs_history, depth_image_latent) 与显式双支循环/门状态。"""

    def __init__(self, student: ProofEquivariantRssmStudent):
        super().__init__()
        self.normalizer = (
            deepcopy(student.normalizer).cpu().eval().requires_grad_(False)
        )
        self.prop_encoder = (
            deepcopy(student.prop_encoder).cpu().eval().requires_grad_(False)
        )
        memory_ref = copy(student.memory)
        memory_ref.hidden_state = None
        self.memory = deepcopy(memory_ref).cpu().eval().requires_grad_(False)
        self.log_var_head = (
            deepcopy(student.log_var_head).cpu().eval().requires_grad_(False)
        )
        self.gate_head = deepcopy(student.gate_head).cpu().eval().requires_grad_(False)
        self.actor = deepcopy(student.actor).cpu().eval().requires_grad_(False)

        self.observation_dim = student.observation_dim
        self.observation_term_dims = student.observation_term_dims
        self.history_length = student.history_length
        self.prop_dim = self.observation_dim * self.history_length
        self.cnn_latent_dim = student.cnn_latent_dim
        self.deter_dim = student.memory.deter_dim
        self.stoch_dim = student.memory.stoch_dim
        self.log_var_min = student.log_var_min
        self.log_var_max = student.log_var_max
        self.close_threshold = student.close_threshold
        self.open_threshold = student.open_threshold

        self.register_buffer(
            "current_frame_indices", student.current_frame_indices.cpu().clone()
        )
        self.register_buffer(
            "observation_permutation", student.observation_permutation.cpu().clone()
        )
        self.register_buffer(
            "observation_signs", student.observation_signs.cpu().clone()
        )
        self.register_buffer(
            "action_permutation", student.action_permutation.cpu().clone()
        )
        self.register_buffer("action_signs", student.action_signs.cpu().clone())

    def _flatten_history(self, framed: Tensor) -> Tensor:
        return torch.cat(
            [
                term.flatten(1)
                for term in framed.split(self.observation_term_dims, dim=-1)
            ],
            dim=-1,
        )

    def forward(
        self,
        obs: Tensor,
        deter_in: Tensor,
        stoch_in: Tensor,
        gate_open_in: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """单步推理：输入 obs=[B, 450+2*C_v] 与状态 [B, 2, *]，返回动作、下一状态与门控遥测。"""
        prop_history = obs[:, : self.prop_dim]
        depth_orig = obs[:, self.prop_dim : self.prop_dim + self.cnn_latent_dim]
        depth_mirr = obs[:, self.prop_dim + self.cnn_latent_dim :]

        framed = prop_history.reshape(-1, self.history_length, self.observation_dim)
        mirrored = (
            framed.index_select(-1, self.observation_permutation)
            * self.observation_signs
        )
        normalized = self.normalizer(
            self._flatten_history(torch.cat((framed, mirrored), dim=0))
        )
        current = normalized.index_select(-1, self.current_frame_indices)
        prop_latent = self.prop_encoder(normalized)
        cnn_latent = torch.cat((depth_orig, depth_mirr), dim=0)

        # 状态布局 [B, 2, D] 转为成对批维 [2B, D] 执行共享单步转移。
        deter_2b = deter_in.transpose(0, 1).reshape(-1, self.deter_dim)
        stoch_2b = stoch_in.transpose(0, 1).reshape(-1, self.stoch_dim)
        prev_open_2b = gate_open_in.transpose(0, 1).reshape(-1, 1)

        mu, next_deter_2b, next_stoch_2b = self.memory.step(
            torch.cat((prop_latent, cnn_latent), dim=-1), deter_2b, stoch_2b
        )
        log_var = self.log_var_head(
            torch.cat((mu, cnn_latent, prop_latent), dim=-1)
        ).clamp(self.log_var_min, self.log_var_max)
        raw_gate = torch.sigmoid(
            self.gate_head(torch.cat((prop_latent, log_var, mu), dim=-1))
        )
        # 使用浮点迟滞算术以兼容全部 ONNX Runtime 后端（对齐 proof-loco student_export.py）。
        above_close = (raw_gate >= self.close_threshold).to(dtype=raw_gate.dtype)
        above_open = (raw_gate >= self.open_threshold).to(dtype=raw_gate.dtype)
        gate = prev_open_2b * above_close + (1.0 - prev_open_2b) * above_open

        actions_2b = self.actor(torch.cat((prop_latent, current, gate * mu), dim=-1))
        orig, mirr = actions_2b.chunk(2, dim=0)
        actions = 0.5 * (
            orig + mirr.index_select(-1, self.action_permutation) * self.action_signs
        )

        deter_out = next_deter_2b.reshape(2, -1, self.deter_dim).transpose(0, 1)
        stoch_out = next_stoch_2b.reshape(2, -1, self.stoch_dim).transpose(0, 1)
        gate_out = gate.reshape(2, -1, 1).transpose(0, 1)
        raw_gate_out = raw_gate.reshape(2, -1, 1).transpose(0, 1)
        log_var_mean = (
            log_var.reshape(2, -1, log_var.shape[-1]).mean(dim=(0, 2)).unsqueeze(-1)
        )
        return actions, deter_out, stoch_out, gate_out, raw_gate_out, log_var_mean


class StudentPolicyExport(nn.Module):
    """合并版单图导出：输入本体历史、深度图与循环/门状态，直接输出控制动作与下一状态。"""

    def __init__(self, student: ProofEquivariantRssmStudent):
        super().__init__()
        self.encoder = StudentDepthEncoderExport(student)
        self.actor = StudentActorExport(student)

    def forward(
        self,
        obs_history: Tensor,
        depth_image: Tensor,
        deter_in: Tensor,
        stoch_in: Tensor,
        gate_open_in: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        packed = torch.cat((obs_history, self.encoder(depth_image)), dim=-1)
        return self.actor(packed, deter_in, stoch_in, gate_open_in)


def _write_onnx(
    module: nn.Module,
    dummy_inputs: tuple[Tensor, ...],
    path: Path,
    input_names: list[str],
    output_names: list[str],
    information: dict,
) -> None:
    import onnx

    dynamic_axes = {name: {0: "batch"} for name in (*input_names, *output_names)}
    torch.onnx.export(
        module,
        dummy_inputs,
        str(path),
        export_params=True,
        opset_version=18,
        dynamo=False,
        input_names=input_names,
        output_names=output_names,
        external_data=False,
        dynamic_axes=dynamic_axes,
    )
    model = onnx.load(str(path))
    for key, value in information.items():
        entry = model.metadata_props.add()
        entry.key = key
        entry.value = json.dumps(value, ensure_ascii=False, allow_nan=False)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def export_student_policy(
    student: ProofEquivariantRssmStudent,
    directory: Path,
    *,
    iteration: int,
    metadata: dict,
) -> dict[str, Path]:
    """离线导出双拆分 ONNX（depth_encoder / actor）、合并 policy.onnx 及 policy.json 元数据。"""
    dest = Path(directory)
    dest.mkdir(parents=True, exist_ok=True)
    encoder = StudentDepthEncoderExport(student)
    actor = StudentActorExport(student)
    combined = StudentPolicyExport(student)

    depth_dummy = torch.zeros(1, *encoder.image_shape)
    obs_dummy = torch.zeros(1, actor.prop_dim + 2 * actor.cnn_latent_dim)
    prop_dummy = torch.zeros(1, actor.prop_dim)
    deter_dummy = torch.zeros(1, 2, actor.deter_dim)
    stoch_dummy = torch.zeros(1, 2, actor.stoch_dim)
    gate_dummy = torch.zeros(1, 2, 1)

    actor_in_names = ["obs", "deter_in", "stoch_in", "gate_open_in"]
    actor_out_names = [
        "actions",
        "deter_out",
        "stoch_out",
        "gate_open_out",
        "raw_gate_out",
        "log_var_mean",
    ]
    policy_in_names = [
        "obs_history",
        "depth_image",
        "deter_in",
        "stoch_in",
        "gate_open_in",
    ]

    actor_outputs_spec = {
        "actions": [None, student.action_dim],
        "deter_out": [None, 2, actor.deter_dim],
        "stoch_out": [None, 2, actor.stoch_dim],
        "gate_open_out": [None, 2, 1],
        "raw_gate_out": [None, 2, 1],
        "log_var_mean": [None, 1],
    }
    information = {
        **metadata,
        "format": "xz2_proof_depth_student_policy_v1",
        "model_id": student.model_id,
        "iteration": int(iteration),
        "observation_dim": student.observation_dim,
        "history_length": student.history_length,
        "action_dim": student.action_dim,
        "history_order": "frame_major_oldest_first",
        "encoder_history_order": "term_major_oldest_first",
        "history_reset": "repeat_initial_frame",
        "depth_frame_order": "oldest_first_10hz",
        "gate_open_dtype": "float32",
        "export_network_precision": "fp32",
        "architecture": {
            "equivariance": "S1_left_right_reflection_C2_2B",
            "memory": "M1_corrected_deterministic_rssm_full_tanh_range",
            "cnn_channels": list(student.cfg.cnn_channels),
            "cnn_proj_hidden": list(student.cfg.cnn_proj_hidden),
            "cnn_proj_out": student.cnn_latent_dim,
            "rssm_deter_dim": actor.deter_dim,
            "rssm_stoch_dim": actor.stoch_dim,
            "gate_thresholds": list(student.cfg.gate_thresholds),
            "log_var_clip": list(student.cfg.log_var_clip),
        },
        "exports": {
            "depth_encoder": {
                "inputs": {"depth_image": [None, *encoder.image_shape]},
                "outputs": {"depth_image_latent": [None, 2 * encoder.cnn_latent_dim]},
            },
            "actor": {
                "inputs": {
                    "obs": [None, actor.prop_dim + 2 * actor.cnn_latent_dim],
                    "deter_in": [None, 2, actor.deter_dim],
                    "stoch_in": [None, 2, actor.stoch_dim],
                    "gate_open_in": [None, 2, 1],
                },
                "outputs": actor_outputs_spec,
            },
            "policy": {
                "inputs": {
                    "obs_history": [None, actor.prop_dim],
                    "depth_image": [None, *encoder.image_shape],
                    "deter_in": [None, 2, actor.deter_dim],
                    "stoch_in": [None, 2, actor.stoch_dim],
                    "gate_open_in": [None, 2, 1],
                },
                "outputs": actor_outputs_spec,
            },
        },
    }

    paths = {
        "depth_encoder": dest / f"depth_encoder_{iteration}.onnx",
        "actor": dest / f"actor_{iteration}.onnx",
        "policy": dest / f"policy_{iteration}.onnx",
        "metadata": dest / f"policy_{iteration}.json",
    }
    _write_onnx(
        encoder,
        (depth_dummy,),
        paths["depth_encoder"],
        ["depth_image"],
        ["depth_image_latent"],
        information,
    )
    _write_onnx(
        actor,
        (obs_dummy, deter_dummy, stoch_dummy, gate_dummy),
        paths["actor"],
        actor_in_names,
        actor_out_names,
        information,
    )
    _write_onnx(
        combined,
        (prop_dummy, depth_dummy, deter_dummy, stoch_dummy, gate_dummy),
        paths["policy"],
        policy_in_names,
        actor_out_names,
        information,
    )
    paths["metadata"].write_text(
        json.dumps(information, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )

    fixed_names = {
        "depth_encoder": "depth_encoder.onnx",
        "actor": "actor.onnx",
        "policy": "policy.onnx",
        "metadata": "policy.json",
    }
    for key, src in paths.items():
        shutil.copyfile(src, dest / fixed_names[key])
    return paths
