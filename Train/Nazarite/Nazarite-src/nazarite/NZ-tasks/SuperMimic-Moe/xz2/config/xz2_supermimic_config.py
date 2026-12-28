# Copyright (c) 2026-2027 zh
"""内容：声明 XZ2 参考模型、混合专家策略、速度命令及地形相关奖励。"""

import math
from dataclasses import dataclass
from typing import ClassVar, Literal

from ...common.supermimic.base_config import BaseConfig
from ...common.supermimic.config import SuperMimicConfig


class XZ2SuperMimicCfg(BaseConfig):
    """XZ2 训练配方，按 1024 个环境对齐 Go2 的采样比例和衰减数据量。"""

    algorithm = "moe_history"
    flat_walk_enabled = True  # 仅作用于 Flat 和 Rough 中的平地地块。

    def __init__(self, terrain_mode="flat"):
        super().__init__()
        self.terrain.mode = terrain_mode
        if terrain_mode == "rough":
            # 1024 × 2.5 × 60,000 = 1.536 亿条真实转移，不含预填。
            self.algo.lr_decay_iterations = 60_000
            self.algo.lr_final_frac = 0.10

    def validate_flat_walk(self):
        """在编译内核前校验采样分布、速度范围和奖励分母。"""
        cmd, reward = self.commands, self.reward
        probabilities = (
            cmd.rel_standing_envs,
            cmd.rel_low_speed_envs,
            cmd.rel_flat_forward_envs,
        )
        if self.flat_walk_enabled:
            if not all(0 <= p <= 1 for p in probabilities) or sum(probabilities) > 1:
                raise ValueError(
                    "Flat command probabilities must be nonnegative and sum to at most 1"
                )
            low, high = cmd.low_speed_range
            normal, maximum = cmd.flat_forward_speed_range
            minimum = max(
                reward.stand_still_command_threshold, reward.gait.command_threshold
            )
            if not minimum < low <= high <= normal <= maximum < math.inf:
                raise ValueError("Invalid low_speed_range or flat_forward_speed_range")
        if not (
            0 < reward.flat_stuck_speed_ratio < math.inf
            and 0 < reward.stuck_speed_threshold < math.inf
            and 0 <= reward.stuck_command_threshold < math.inf
        ):
            raise ValueError("Invalid stuck speed ratio or thresholds")
        if not 0 < reward.stand_min_force_ratio <= 0.25:
            raise ValueError("stand_min_force_ratio must be in (0, 0.25]")
        slow, fast = reward.stand_load_speed_range
        if (
            not 0 <= slow < fast < math.inf
            or not 0 <= reward.stand_load_yaw_radius < math.inf
        ):
            raise ValueError("Invalid stand_load_speed_range or stand_load_yaw_radius")
        if not 0 <= reward.flat_pitch_tolerance_deg < 90:
            raise ValueError("flat_pitch_tolerance_deg must be in [0, 90)")
        if not (
            0 < reward.flat_pitch_scale_deg < math.inf
            and 0 < reward.stand_variance_tau_s < math.inf
            and 0 < reward.stand_load_scale_n < math.inf
        ):
            raise ValueError("Invalid flat pitch or standing variance scales")
        for joint in ("hip", "thigh", "shank"):
            if not 0 < reward.posture.std_flat_walking[joint] < math.inf:
                raise ValueError("std_flat_walking must be finite and positive")

    def start_wall_finetune(self, iteration: int):
        """在指定轮次重新开始一次高墙专项余弦衰减，后续续训读取配置快照。"""
        self.terrain.high_wall_finetune = True
        self.algo.learning_rate = 1e-4
        self.algo.lr_final_frac = 0.10
        self.algo.lr_decay_iterations = 20_000
        self.algo.lr_decay_start_iteration = iteration

    @dataclass
    class algo(SuperMimicConfig):
        """本机器人的实际训练配方；驱动策略参数在runner.driver中维护。"""

        # ---------- 采集与回放 ----------
        replay_capacity: int = 1000
        collect_steps: float = 2.5  # 每轮平均真实控制步，2／3步交替。
        wm_prioritized_frac: float = 0.25
        wm_archive_frac: float = 0.25
        archive_size: int = 100000
        archive_keep_prob: float = 0.02

        # ---------- 世界模型与想象 ----------
        wm_hidden: tuple[int, ...] = (1024, 1024, 1024)
        wm_window: int = 8
        # 1024 × 2.5 = 2560 条真实转移。每轮抽取 512 × 5 个世界模型窗口。
        wm_batch: int = 512
        wm_updates: int = 5
        imag_batch: int = 512  # 512 × 32 / 2560 = 6.4 个想象步 / 真实步。
        horizon: int = 32
        gamma: float = 0.99
        lam: float = 0.95

        # ---------- 策略与价值网络 ----------
        actor_hidden: tuple[int, ...] = (512, 256, 128)
        critic_hidden: tuple[int, ...] = (512, 256, 128)
        moe_expert_num: int = 8
        moe_hidden: tuple[int, ...] = (512, 256, 128)
        moe_latent_dim: int = 32  # 另附3维当前机身线速度，不参与潜特征L2归一化。
        velocity_loss_coef: float = 1.0  # 真实同一时刻机身线速度的MSE监督权重。

        # ---------- 优化与排期 ----------
        learning_rate: float = 4e-4
        actor_lr_scale: float = 4.0
        actor_optimizer: str = "muon_adam"
        wm_optimizer: str = "muon_adam"
        muon_weight_decay: float = 0.1
        warmup_iterations: int = 0
        wm_rewarmup_iterations: int = 1500
        critic_warmup_iterations: int = 500
        actor_ramp_iterations: int = 500
        lr_decay_iterations: int = 40_000  # 1.024 亿条真实转移，不含预填。
        lr_final_frac: float = 0.03
        critic_epochs: int = 5
        critic_minibatches: int = 4
        grad_clip: float = 1.0
        grad_clip_element: float = 0.1

        # ---------- 探索噪声 ----------
        action_noise: float = 0.3  # 采用本项目消融配方；标准差为动作缩放前单位，论文表A.5默认0.1。
        collect_det_frac: float = 0.25  # 各地形按比例分配无额外动作探索噪声的环境。

        # ---------- 编译与回滚 ----------
        compile_imagination: bool = True  # 编译想象单步、完整lambda-return与critic损失。
        compile_backend: str = "inductor"
        collapse_falls: float = 3.0
        collapse_interval: int = 50

    class env:
        """固定任务协议的维度、环境规模及回合预算。"""

        num_envs = 1024
        num_actions = 12
        scene_extent = 2.0
        seed = 0
        episode_length_s = 20.0
        num_obs_history = 5
        history_size = num_obs_history
        # 角速度、投影重力、关节偏差、关节速度、上一动作、命令、步态相位。
        num_observations = 47
        num_obs = num_observations * num_obs_history
        num_critic_obs = 262
        num_privileged_obs = num_critic_obs

    class experiment:
        """声明步态相位观测与想象端接触来源。"""

        contact_source = "model"  # 想象端默认使用受监督接触概率；height可显式选择足高近似对照。
        actor_phase = True

    class sim:
        """平地和粗糙地形共用的仿真预算；物理步长以秒计。"""

        nconmax = None
        njmax = 300
        broadphase: Literal["nxn", "sap_tile", "sap_segmented"] = "nxn"
        solver: Literal["newton", "cg", "pgs"] = "cg"
        timestep = 0.005
        iterations = 10
        ls_iterations = 20
        ccd_iterations = 50  # 凸碰撞迭代上限；EPA临时显存随该值线性增长。

    class reset:
        """回合重置的位姿与速度扰动；不改变真实课程分配的出生地块。"""

        base_offset = {
            "pose_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (0.0, 0.0),
                "yaw": (-3.14, 3.14),
            },
            "velocity_range": {},
        }
        joint_offset = {"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0)}

    class viewer:
        """XZ2跟随相机；距离以米计，角度以度计。"""

        distance = 1.5
        elevation = -10.0
        azimuth = 90.0

    class noise:
        """只扰动新生成的盲本体帧，历史帧不重复加噪。"""

        add_noise = True
        noise_level = 1.0

        class noise_scales:
            """对称均匀噪声的半幅，单位与对应观测相同。"""

            base_ang_vel = 0.2  # rad/s。
            projected_gravity = 0.05
            joint_pos = 0.01  # rad。
            joint_vel = 1.5  # rad/s。

    class runner:
        """本机器人的训练目标、保存节奏与执行预算；命令行可显式覆盖。"""

        max_iterations = 100000
        save_interval = 500
        log_interval = 1
        metric_interval = 10  # 设备端汇总展示指标，每10轮回读并写TensorBoard。
        imag_microbatch = 4096
        critic_microbatch = 32768
        wm_compile = True  # 编译完整八步监督及损失。
        fused_adam = True
        cuda_graph = True  # CUDA默认捕获模型、actor和critic更新；CPU使用原执行方式。
        detailed_timing = False  # 可显式开启图外采样／更新细分，原有阶段计时继续保留。
        timing_interval = 1  # 正整数；图准备及首次阶段强制采样，其余按此轮数间隔记录。
        replay_history_storage = "frames"  # 默认压缩带噪历史；full保留完整存储作显式对照。
        wm_bf16 = True  # 世界模型MLP默认使用CUDA BF16，监督与想象一致。
        actor_bf16 = True  # 策略MLP默认使用CUDA BF16，MoE卷积仍为FP32。
        critic_bf16 = True  # 价值MLP默认使用CUDA BF16，输出与返回递推仍为FP32。
        enable_control_updates = True
        standing_zero_noise = True  # 站立命令采集关闭额外动作噪声，保留固定无噪声组。

        class driver:
            """外部策略在真实采集中代替当前策略行动，只贡献数据而不参与更新。"""

            policy = ""
            expert_policy = ""
            # 与参考 driver_frac=0.25 一致；未设置 policy 时该占比不生效。
            frac = 0.25
            expert_frac = 0.0
            fade_iterations = (1_000_000_000, 1_000_000_000)

    class control:
        """内置位置执行器对齐 legged_wbc_mjlab XZ2；动作比例按关节类型显式设置。"""

        stiffness = {"hip": 32.5, "thigh": 32.5, "shank": 35.5}
        damping = {"hip": 1.9, "thigh": 1.9, "shank": 1.8}
        effort_limit = {"hip": 31.7, "thigh": 31.7, "shank": 31.7}
        armature = {"hip": 0.025392063, "thigh": 0.025392063, "shank": 0.025392063}
        action_scales = {"hip": 0.25, "thigh": 0.5, "shank": 0.5}
        decimation = 4
        soft_joint_pos_limit_factor = 0.95
        velocity_limit: float | None = 15.0  # rad/s，物理子步和想象积分共用。
        delay_min_lag = 0
        delay_max_lag = 3
        delay_hold_prob = 0.0
        delay_update_period = 4
        delay_per_env_phase = False

    class collision:
        """Mirror the MJCF values; ``xz2.xml`` remains the runtime source."""

        foot_condim = 6
        body_condim = 1
        foot_priority = 1
        foot_friction = (0.4, 0.02, 0.01)
        solref = (0.02, 1.0)
        enable_self_collision = True

    class init_state:
        # Match XZ2-HIM's calibrated 0.306 m standing pose.
        pos = [0.0, 0.0, 0.306]
        default_joint = {
            "FL_hip_joint": 0.0,
            "FL_thigh_joint": 0.97798,
            "FL_shank_joint": -1.84901,
            "FR_hip_joint": 0.0,
            "FR_thigh_joint": 0.97798,
            "FR_shank_joint": -1.83671,
            "RR_hip_joint": 0.0,
            "RR_thigh_joint": 0.97798,
            "RR_shank_joint": -1.84941,
            "RL_hip_joint": 0.0,
            "RL_thigh_joint": 0.97798,
            "RL_shank_joint": -1.84096,
        }

    class terrain:
        """Ri-5036 HIM地形；难度采用XZ2 HIM行走表现课程。"""

        mode = "flat"
        seed = None
        patch_size_m = (8.0, 8.0)
        core_rows = 10
        num_cols = 20  # 参考值；MjLab课程模式按八种子地形实际生成八列。
        # HIM 的实体梯形坡面参数。
        slope_start_x = 1.6
        slope_height_range = (0.06, 0.36)
        slope_angle_range = (10.0, 40.0)
        slope_deck_length = 0.8
        # 按难度从易到难插值，台阶面由 0.35 m 收窄到 0.25 m。
        stairs_step_width_range = (0.35, 0.25)
        outer_flat_width_m = 20.0
        max_init_level = 1
        flat_min_fraction = 0.15  # Rough 训练中平地环境实际占比下限。
        high_wall_base_probability = 0.15
        high_wall_min_probability = 0.12  # 自适应归一化后的重采样概率下限。
        high_wall_max_init_level = 3
        high_wall_promotion_wins = 2
        high_wall_challenge_probability = 0.20  # 常规训练偶尔尝试高 1–2 级。
        high_wall_finetune = False  # 专项微调按下列分组直接抽取，不改写常规等级。
        high_wall_level_groups = ((3, 5, 0.20), (6, 7, 0.50), (8, 9, 0.30))
        high_wall_crossing_clearance = 0.4
        high_wall_hold_s = 1.0  # 连续越过判定线且未摔倒，提前按超时结束。
        landing_hold_s = 0.2
        adaptive_type_sampling = True
        adaptive_sampling_floor = 0.25
        adaptive_sampling_temperature = 1.0
        adaptive_warmup_episodes = 20
        type_success_ema_alpha = 0.05
        curriculum = True
        field_resolution_m = 0.02
        field_half_m = 6.5
        field_cache_dir = "logs/heightfields"
        scan_size_m = (1.2, 0.72)
        scan_resolution_m = 0.12

    class domain_randomization:
        """创建环境时固定分配物理参数，并按HIM周期施加速度扰动。"""

        enabled = True
        friction_range = (0.3, 1.6)
        encoder_bias_range = (-0.015, 0.015)
        com_range = {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.05, 0.05)}
        pd_gain_range = (0.9, 1.1)
        effort_limit_range = (0.9, 1.1)
        inertia_mass_scale_range = (0.8, 1.2)
        push_interval_s: tuple[float, float] = (5.0, 6.0)
        push_velocity_range = {
            "x": (-0.5, 0.5),
            "y": (-0.5, 0.5),
            "z": (-0.4, 0.4),
            "roll": (-0.52, 0.52),
            "pitch": (-0.52, 0.52),
            "yaw": (-0.78, 0.78),
        }

    class commands:
        """HIM采样及heading反馈；新奖励评价body平移与world yaw。"""

        reference_steps_per_iteration = 1
        initial_ranges = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0))
        stages = []
        zero_probability_start = 0.15
        zero_probability_end = 0.15
        zero_probability_iterations = 1
        resampling_time = (4.0, 12.0)
        heading_command = True
        heading_range = (-3.14, 3.14)
        heading_control_stiffness = 0.5
        rel_heading_envs = 1.0
        rel_standing_envs = 0.15
        # 非平地普通直行采样保留原配置，定向越障始终使用前进命令。
        rel_forward_envs = 0.10
        forward_only_speed_range = (0.3, 1.0)  # 定向越障回合
        ordinary_forward_min_speed = 0.5
        # 平地按站立、慢速直行、普通直行、全向四类互斥采样。
        rel_low_speed_envs = 0.25
        low_speed_range = (0.11, 0.30)
        rel_flat_forward_envs = 0.25
        flat_forward_speed_range = (0.30, 1.00)
        uphill_forward_fraction = 0.7  # 倒金字塔从底部出发，每回合抽样一次

    class reward:
        """机体系平移及指定HIM奖励；各项先返回奖励率。"""

        tracking_linear_frame = "body"
        tracking_linear_variance = 0.25
        tracking_angular_variance = 0.25
        pose_tracking_gate = True  # 移动时以实际速度跟踪门控姿态奖励；站立保留原评分。
        fall_angle = math.radians(70)
        fall_softness_deg = 5.0
        stand_still_command_threshold = 0.1  # 命令平移模长加偏航绝对值不超过阈值时启用。
        foot_slip_command_threshold = 0.1  # 命令平移模长加偏航绝对值超过阈值时启用。
        stuck_command_threshold = 0.1  # 仅对前进或后退命令启用，m/s。
        stuck_speed_threshold = 0.1  # 沿命令方向的机身速度，m/s。
        stuck_temperature = 0.05  # sigmoid 过渡宽度，m/s。
        flat_stuck_speed_ratio = 0.4  # 阈值上限仍为 stuck_speed_threshold。
        flat_pitch_tolerance_deg = 2.0
        flat_pitch_scale_deg = 12.0  # 角度超出死区 4° 时，奖励率约 -0.222。
        stand_variance_tau_s = 0.12
        stand_load_scale_n = 40.0  # 单足垂向力的归一化尺度。
        stand_min_force_ratio = 0.10
        stand_load_speed_range = (0.10, 0.50)  # m/s，低端全开，高端关闭。
        stand_load_yaw_radius = 0.25  # m，将转速换算为机身边缘线速度。
        stumble_ratio = 5.0  # 水平接触力超过竖直接触力绝对值的该倍数时判为绊脚。
        leg_collision_force_threshold = 1.0  # 任一腿部几何体对地接触力模严格超过该值时惩罚，N。
        hip_pos_command_threshold = 0.1  # 侧移及转向命令绝对值均不超过阈值时约束髋角。
        soft_landing_command_threshold = 0.1  # 命令平移模长加偏航绝对值超过阈值时约束落地力。

        class gait:
            """相位按来源足名配置；软接触只用于想象近似。"""

            period = 0.6
            offsets = {"FR": 0.0, "FL": 0.5, "RR": 0.5, "RL": 0.0}
            stance_fraction = 0.56
            command_threshold = 0.1
            contact_height = 0.035  # 指定参考train.py稀有窗口采用的足端中心触地阈值，米。
            contact_softness = 0.005  # 想象接触过渡宽度，米；属于本次软化适配。

        class posture:
            walking_threshold = 0.1
            running_threshold = 1.5
            std_standing = {"hip": 0.05, "thigh": 0.1, "shank": 0.15}
            std_walking = {"hip": 0.15, "thigh": 0.35, "shank": 0.5}
            std_flat_walking: ClassVar[dict[str, float]] = {
                "hip": 0.15,
                "thigh": 0.30,
                "shank": 0.40,
            }
            std_running = {"hip": 0.15, "thigh": 0.35, "shank": 0.5}

        class scales:
            track_linear_velocity = 2.0
            track_angular_velocity = 2.0
            stuck = -1.0
            is_terminated = -100.0  # 失败终止奖励率；想象端使用软失败概率，正常超时不罚。
            action_rate_l2 = -0.1
            joint_pos_limits = -10.0
            body_ang_vel = -0.05
            foot_gait = 0.5
            feet_air_time = 0.2
            pose = 0.5
            flat_pose = 0.8  # 平地行走时替代 pose，二者不叠加。
            flat_pitch = -2.0
            stand_load_balance = -0.5
            stand_foot_support = -0.3
            stand_action_variance = -3.0
            stand_load_variance = -1.0
            lin_vel_z = -2.0
            body_orientation_l2 = -0.2
            smoothness = -0.01
            stand_still = -2.0
            stand_still_joint_vel_l2 = -0.1  # 仅在站立命令下约束关节速度，权重是待训练验证的初值。
            foot_slip = -0.1
            joint_acc_l2 = -3.0e-7
            stumble = -0.1
            joint_torques_l2 = -2.0e-5
            leg_collision = -1.0
            angular_momentum = -0.025
            hip_pos = -1.0
            soft_landing = -3.0e-3
