# Copyright (c) 2026-2027 zh
"""
内容：
    定义XZ2 SuperMimic训练任务标识及命令行启动参数。
"""

from dataclasses import dataclass
from pathlib import Path

from nazarite.tasks.xz2.supermimic import XZ2_SUPERMIMIC_TASKS

TASK_MODES = XZ2_SUPERMIMIC_TASKS


@dataclass(frozen=True)
class SuperMimicTrainConfig:
    """仅声明启动参数及显式覆盖；训练默认由机器人Python配置提供。"""

    device: str = "cuda:0"
    """单个运行设备，例如cpu或cuda:0。"""
    num_envs: int | None = None
    """覆盖并行环境数量；训练至少使用两个并行环境。"""
    seed: int | None = None
    """覆盖任务及网络随机种子。"""
    max_iterations: int | None = None
    """覆盖runner目标总轮数；未指定时沿用配置，续训仍解释为目标总轮数。"""
    lr_decay_iterations: int | None = None
    """余弦衰减持续轮数，专项微调从加载的轮次起算。"""
    wall_finetune: bool = False
    """从 Rough 检查点启动高墙分级微调和新的余弦周期，后续普通续训沿用快照。"""
    flat_walk_enabled: bool | None = None
    """覆盖平地采样和奖励。旧快照续训默认开启，显式传 False 可沿用旧行为。"""
    save_interval: int | None = None
    """覆盖runner保存间隔；最后一轮也保存，塌缩护栏预警时跳过该保存点。"""
    log_interval: int | None = None
    """覆盖终端分区日志间隔；仅在指标汇总完成的轮次打印。"""
    metric_interval: int | None = None
    """覆盖设备指标汇总及TensorBoard写入间隔；首轮、护栏与返回边界强制汇总。"""
    imag_microbatch: int | None = None
    """覆盖单次想象反传的种子数上限；未指定时沿用runner配置。"""
    critic_microbatch: int | None = None
    """覆盖单次critic反传的样本数上限；未指定时沿用runner配置。"""
    wm_compile: bool | None = None
    """覆盖完整世界模型监督及损失的编译开关；后端沿用algo.compile_backend。"""
    fused_adam: bool | None = None
    """覆盖全部优化器及护栏重建的fused Adam开关；未指定时沿用runner配置。"""
    cuda_graph: bool | None = None
    """覆盖CUDA更新图开关；CUDA默认启用且需要fused Adam，CPU使用原执行方式。"""
    detailed_timing: bool | None = None
    """覆盖训练阶段详细计时开关；会话完整墙钟在两种状态均记录。"""
    timing_interval: int | None = None
    """覆盖详细阶段的采样间隔，单位为迭代；首次使用和图捕获轮强制记录。"""
    replay_history_storage: str | None = None
    """覆盖回放历史存储：full完整历史，frames实际带噪单帧；不改变策略输入。"""
    wm_bf16: bool | None = None
    """覆盖世界模型MLP的BF16开关；需要原生BF16 CUDA设备，输出及状态积分仍为FP32。"""
    actor_bf16: bool | None = None
    """覆盖策略MLP的BF16开关；归一化、MoE分组卷积、门控融合仍为FP32。"""
    critic_bf16: bool | None = None
    """覆盖价值MLP的BF16开关；输出、价值损失和返回递推仍为FP32。"""
    log_root: str = "logs/rsl_rl"
    resume: Path | None = None
    """本地参数检查点；默认读取其同目录task_config.json。"""
    continue_run: bool = False
    """与参考一致：False只热启动参数并从第1轮训练，True接续检查点轮次。"""
    reset_critic: bool = False
    """加载检查点时重新初始化critic，并按参考冻结actor以预热critic。"""
    task_config: Path | None = None
    """任务参数JSON或runner的task_config.json快照，可覆盖网络与学习预算。"""
    model_only: bool | None = None
    """True只拟合世界模型；新训练默认False，续训默认保持原快照模式。"""
