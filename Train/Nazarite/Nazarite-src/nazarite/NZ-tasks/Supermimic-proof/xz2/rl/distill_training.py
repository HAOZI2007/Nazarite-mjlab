# Copyright (c) 2026-2027 zh
"""内容：装配 XZ2 PROOF 深度学生在线 DAgger 蒸馏训练、检查点持久化与 TensorBoard 日志。"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timedelta
from pathlib import Path

import torch
import tyro
from torch.utils.tensorboard import SummaryWriter

import mjlab
from mjlab.utils.torch import configure_torch_backends

from ...common.proof_distill import (
    DistillRolloutStorage,
    ProofDistillAlgoCfg,
    ProofDistiller,
    ProofEquivariantRssmStudent,
    ProofStudentModelCfg,
)
from ...common.supermimic.interfaces import AlgorithmSpec, append_history
from ...common.supermimic.runtime import (
    configure_compile_cache,
    configure_cuda_libdevice,
)
from ..config.loading import load_task_config
from ..config.xz2_distill_config import XZ2ProofDistillCfg
from ..mdp.reference_task import XZ2ReferenceTaskModel
from .checkpoints import checkpoint_actor
from .distill_adapter import XZ2DistillAdapter

# ---------- 训练 CLI 参数 ----------


@dataclass(frozen=True)
class DistillTrainConfig:
    """PROOF 深度学生在线 DAgger 蒸馏命令行参数。"""

    teacher_checkpoint: Path
    """冻结的高程图教师检查点（xz2_supermimic_proof_teacher_v1），例如 Parkour 训练目录下的 model_100000.pt。"""
    device: str = "cuda:0"
    """运行设备，例如 cuda:0 或 cpu。"""
    num_envs: int | None = None
    """覆盖并行环境数；默认沿用配置（1024）。"""
    seed: int | None = None
    """覆盖随机种子。"""
    max_iterations: int | None = None
    """覆盖目标总蒸馏轮数（默认 100000）；续训时为目标总轮数。"""
    save_interval: int | None = None
    """覆盖检查点保存间隔（默认 500）。"""
    log_interval: int | None = None
    """覆盖终端摘要打印间隔（默认 10）。"""
    warmup_iterations: int | None = None
    """覆盖教师控机热身轮数（默认 500）。"""
    learning_rate: float | None = None
    """覆盖学生优化器学习率（默认 1e-4）。"""
    use_bf16: bool | None = None
    """覆盖 CUDA BF16 混合精度开关（默认 True，CPU 运行时自动关闭）。"""
    use_muon: bool | None = None
    """覆盖 Muon+AdamW 优化器开关（默认 True）。"""
    compile_distill: bool | None = None
    """覆盖固定形状蒸馏编译；--no-compile-distill 可无值关闭。"""
    resume: Path | None = None
    """从已有学生检查点恢复（xz2_proof_depth_student_v1）。"""
    continue_run: bool = False
    """True 接续学生轮次与优化器状态；False 仅热启动学生权重并从第 1 轮开始。"""
    task_config: Path | None = None
    """自定义任务配置 JSON，可覆盖相机、噪声、网络或蒸馏超参。"""
    log_root: str = "logs/proof_distill"
    experiment_name: str = "xz2_parkour_rssm"
    run_name: str = ""


# ---------- 配置与模型构造 ----------


def _dataclass_from_section(section, cls):
    return cls(**{f.name: getattr(section, f.name) for f in fields(cls)})


def build_student_from_teacher_ckpt(
    teacher_ckpt: dict, student_cfg: ProofStudentModelCfg
) -> ProofEquivariantRssmStudent:
    teacher_spec = AlgorithmSpec(**teacher_ckpt["spec"])
    _, teacher_algo = checkpoint_actor(teacher_ckpt)
    return ProofEquivariantRssmStudent(
        teacher_spec,
        teacher_algo,
        XZ2ReferenceTaskModel.observation_term_dims,
        XZ2ReferenceTaskModel.actor_symmetry,
        student_cfg,
    )


def _resolve_distill_cfg(
    args: DistillTrainConfig,
) -> tuple[XZ2ProofDistillCfg, Path | None, Path | None]:
    resume = (
        Path(args.resume).expanduser().resolve() if args.resume is not None else None
    )
    source = (
        Path(args.task_config).expanduser().resolve()
        if args.task_config is not None
        else None
    )
    if source is None and resume is not None:
        source = resume.parent / "task_config.json"
    cfg = (
        load_task_config(source, base_cfg=XZ2ProofDistillCfg())[0]
        if source is not None
        else XZ2ProofDistillCfg()
    )
    if args.num_envs is not None:
        cfg.env.num_envs = args.num_envs
    if args.seed is not None:
        cfg.env.seed = args.seed
    for attr, value in (
        ("max_iterations", args.max_iterations),
        ("save_interval", args.save_interval),
        ("log_interval", args.log_interval),
        ("latent_warmup_iterations", args.warmup_iterations),
        ("learning_rate", args.learning_rate),
        ("use_bf16", args.use_bf16),
        ("use_muon", args.use_muon),
        ("compile_distill", args.compile_distill),
    ):
        if value is not None:
            setattr(cfg.distill, attr, value)
    return cfg, resume, source


def _format_distill_log(
    iteration: int, target: int, metrics: dict[str, float], elapsed: float, eta: float
) -> str:
    def row(label: str, value: str) -> str:
        return f"{label + ':':>40} {value}"

    phase = (
        "warmup (teacher acting)"
        if metrics["distill/warmup"] > 0.5
        else "online DAgger (student acting)"
    )
    lines = [
        "#" * 80,
        f" Distillation iteration {iteration}/{target} ".center(80),
        "",
        row("Phase", phase),
        row("Steps per second", f"{metrics['perf/total_fps']:.0f}"),
        row("Collection time", f"{metrics['timing/collection_seconds']:.3f}s"),
        row("Learning time", f"{metrics['timing/learning_seconds']:.3f}s"),
        row("Total loss", f"{metrics['loss/total']:.5f}"),
        row("Latent mean MSE", f"{metrics['loss/mu_latent']:.5f}"),
        row("Variance NLL", f"{metrics['loss/nll']:.5f}"),
        row("Gate BCE", f"{metrics['loss/gate']:.5f}"),
    ]
    if "loss/behavior" in metrics:
        lines.append(row("Behavior MSE", f"{metrics['loss/behavior']:.5f}"))
    lines.extend(
        [
            row(
                "Teacher mask / Raw gate / Open",
                f"{metrics['distill/teacher_mask_mean']:.3f} / {metrics['distill/raw_gate_mean']:.3f} / {metrics['distill/gate_open_mean']:.3f}",
            ),
            row("Mean log_var", f"{metrics['distill/log_var_mean']:.3f}"),
            row(
                "Grad norm / LR",
                f"{metrics['distill/grad_norm']:.3f} / {metrics['distill/learning_rate']:.2e}",
            ),
            row("Terrain level", f"{metrics['task/terrain_level']:.3f}"),
            row(
                "Linear / Yaw RMSE",
                f"{math.sqrt(metrics['task/tracking_linear_mse']):.4f} / {math.sqrt(metrics['task/tracking_angular_mse']):.4f}",
            ),
            row(
                "Failures / Timeouts",
                f"{metrics['episode/failures']:.0f} / {metrics['episode/timeouts']:.0f}",
            ),
            "-" * 80,
            row("Iteration time", f"{metrics['timing/iteration_seconds']:.2f}s"),
            row("Time elapsed", str(timedelta(seconds=int(elapsed)))),
            row("ETA", str(timedelta(seconds=int(eta)))),
            "",
        ]
    )
    return "\n".join(lines)


# ---------- 蒸馏主流程 ----------


def launch_distillation(task_id: str, args: DistillTrainConfig) -> Path:
    """运行 PROOF 深度学生在线 DAgger 蒸馏训练，按间隔保存检查点与任务快照。"""
    entry_started = time.perf_counter()
    cfg, resume, source = _resolve_distill_cfg(args)
    teacher_path = Path(args.teacher_checkpoint).expanduser().resolve()
    device = torch.device(args.device)
    if device.type == "cuda":
        configure_compile_cache()
        configure_cuda_libdevice()
    configure_torch_backends()
    # 稀疏重置使CNN批量逐轮变化，关闭前反向的首次形状搜索。
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(cfg.env.seed)

    log_root = (Path(args.log_root).expanduser() / args.experiment_name).resolve()
    run_tag = datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S_%f") + (
        f"_{args.run_name}" if args.run_name else ""
    )
    log_dir = log_root / run_tag
    log_dir.mkdir(parents=True, exist_ok=False)
    (log_dir / "task_config.json").write_text(
        json.dumps({"config": cfg.to_dict()}, indent=2) + "\n", encoding="utf-8"
    )

    print(f"[INFO] Logging distillation experiment in directory: {log_dir}", flush=True)
    print(
        f"[INFO] Task={task_id}, device={device}, envs={cfg.env.num_envs}, seed={cfg.env.seed}",
        flush=True,
    )
    print(f"[INFO] Loading frozen teacher checkpoint: {teacher_path}", flush=True)

    teacher_ckpt = torch.load(teacher_path, map_location="cpu", weights_only=False)
    teacher, _ = checkpoint_actor(teacher_ckpt)
    teacher = teacher.to(device)

    student_cfg = _dataclass_from_section(cfg.student, ProofStudentModelCfg)
    algo_cfg = _dataclass_from_section(cfg.distill, ProofDistillAlgoCfg)
    student = build_student_from_teacher_ckpt(teacher_ckpt, student_cfg).to(device)

    env = XZ2DistillAdapter(cfg, device=str(device))
    storage = DistillRolloutStorage(
        num_steps=algo_cfg.num_steps_per_env,
        num_envs=env.num_envs,
        obs_history_dim=teacher.observation_dim * teacher.history_length,
        image_shape=(
            student_cfg.image_channels,
            student_cfg.image_height,
            student_cfg.image_width,
        ),
        action_dim=teacher.action_dim,
        height_latent_dim=teacher.height_latent_dim,
        device=device,
        depth_fp16=algo_cfg.storage_depth_fp16,
        use_bf16=algo_cfg.use_bf16 and device.type == "cuda",
    )
    distiller = ProofDistiller(student, teacher, storage, algo_cfg)

    iteration = 0
    if resume is not None:
        print(f"[INFO] Loading student checkpoint from: {resume}", flush=True)
        student_ckpt = torch.load(resume, map_location="cpu", weights_only=False)
        distiller.load_state_dict(student_ckpt, load_optimizer=args.continue_run)
        if args.continue_run:
            iteration = int(student_ckpt["iteration"])
            env.load_curriculum_state_dict(student_ckpt["xz2_task"]["curriculum"])

    writer = SummaryWriter(str(log_dir), flush_secs=10)
    arguments = asdict(args)
    for name in ("teacher_checkpoint", "resume", "task_config"):
        value = arguments[name]
        arguments[name] = str(value) if value is not None else None
    origin = {
        "task_id": task_id,
        "started_at": datetime.now().astimezone().isoformat(),
        "teacher_checkpoint": str(teacher_path),
        "resume_from": str(resume) if resume is not None else None,
        "task_config_source": str(source) if source is not None else None,
        "arguments": arguments,
    }
    writer.add_text(
        "run/origin", "```json\n" + json.dumps(origin, indent=2) + "\n```", 0
    )

    def save_checkpoint(step_iter: int) -> Path:
        ckpt_path = log_dir / f"student_{step_iter}.pt"
        payload = {
            **distiller.state_dict(),
            "iteration": step_iter,
            "teacher_spec": teacher_ckpt["spec"],
            "teacher_config": teacher_ckpt["config"],
            "student_config": asdict(student_cfg),
            "distill_config": asdict(algo_cfg),
            "teacher_checkpoint": str(teacher_path),
            "xz2_task": {"curriculum": env.curriculum_state_dict()},
        }
        torch.save(payload, ckpt_path)
        print(f"[INFO] Saved student checkpoint: {ckpt_path}", flush=True)
        return ckpt_path

    try:
        state = env.reset()
        frame = env.task.observe(state, noisy=True)
        history = frame.unsqueeze(1).repeat(1, env.task.spec.history_length, 1)
        student.reset()
        distiller.rollout_start_state = student.get_recurrent_state()

        target_iterations = int(cfg.distill.max_iterations)
        save_interval = int(cfg.distill.save_interval)
        log_interval = int(cfg.distill.log_interval)
        steps_per_env = algo_cfg.num_steps_per_env
        start_iter = iteration
        train_started = time.perf_counter()

        while iteration < target_iterations:
            iter_start = time.perf_counter()
            failures = torch.zeros((), device=device)
            timeouts = torch.zeros((), device=device)
            task_sums: dict[str, torch.Tensor] = {}
            task_counts: dict[str, int] = {}

            distiller.rollout_start_state = student.get_recurrent_state()
            for step_idx in range(steps_per_env):
                camera_updated = step_idx == 0 or env.last_camera_updated
                prev_done_ids = None if step_idx == 0 else env.last_done_ids
                obs_flat = history.flatten(1)
                heightmap = env.task.actor_heightmap(state)
                depth_image, depth_valid_mask = env.get_depth_observation()
                exec_actions, t_actions, t_latent_2b = distiller.act_and_record(
                    obs_flat,
                    heightmap,
                    depth_image,
                    depth_valid_mask,
                    camera_updated=camera_updated,
                    reset_env_ids=prev_done_ids,
                )
                result = env.step(exec_actions)
                done = result.terminated | result.truncated
                distiller.record_step(
                    obs_flat,
                    depth_image,
                    depth_valid_mask,
                    t_actions,
                    t_latent_2b,
                    done,
                    camera_updated=camera_updated,
                )

                failures += result.terminated.sum()
                timeouts += result.truncated.sum()
                for key, value in env.last_metrics.items():
                    t_val = value.detach().float()
                    if key in task_sums:
                        task_sums[key] = task_sums[key] + t_val
                        task_counts[key] += 1
                    else:
                        task_sums[key] = t_val
                        task_counts[key] = 1

                state = result.next_state
                next_frame = env.task.observe(state, noisy=True)
                history = append_history(history, next_frame)
                history = torch.where(
                    done[:, None, None], next_frame.unsqueeze(1), history
                )

            collect_seconds = time.perf_counter() - iter_start
            learn_start = time.perf_counter()
            update_metrics = distiller.update()
            learn_seconds = time.perf_counter() - learn_start
            iter_seconds = time.perf_counter() - iter_start
            iteration += 1

            metrics = {
                **update_metrics,
                "episode/failures": failures.item(),
                "episode/timeouts": timeouts.item(),
                "timing/collection_seconds": collect_seconds,
                "timing/learning_seconds": learn_seconds,
                "timing/iteration_seconds": iter_seconds,
                "perf/total_fps": (env.num_envs * steps_per_env) / iter_seconds,
            }
            for key, value in task_sums.items():
                metrics[f"task/{key}"] = (value / task_counts[key]).item()
            for key, value in env.terrain_level_metrics().items():
                metrics[f"task/{key}"] = value.item()
            for tag, val in metrics.items():
                writer.add_scalar(tag, val, iteration)

            elapsed = time.perf_counter() - train_started
            done_iters = iteration - start_iter
            eta = (elapsed / done_iters) * (target_iterations - iteration)
            if (
                iteration == start_iter + 1
                or iteration % log_interval == 0
                or iteration == target_iterations
            ):
                print(
                    _format_distill_log(
                        iteration, target_iterations, metrics, elapsed, eta
                    ),
                    flush=True,
                )
            if iteration % save_interval == 0 or iteration == target_iterations:
                save_checkpoint(iteration)
    finally:
        writer.close()
        env.close()

    total_seconds = time.perf_counter() - entry_started
    print(
        f"[INFO] Distillation finished at iteration {iteration} in {total_seconds:.2f}s",
        flush=True,
    )
    return log_dir


def distill_train_main(task_id: str, arguments: list[str]) -> None:
    """解析蒸馏 CLI 参数并启动训练。"""
    # 关闭编译的无值别名沿用原带值参数，其余布尔参数保持 MjLab 语法。
    arguments = [
        part
        for argument in arguments
        for part in (
            ("--compile-distill", "False")
            if argument == "--no-compile-distill"
            else (argument,)
        )
    ]
    args = tyro.cli(
        DistillTrainConfig,
        args=arguments,
        prog=f"{sys.argv[0]} {task_id}",
        config=mjlab.TYRO_FLAGS,
    )
    launch_distillation(task_id, args)
