# Copyright (c) 2026-2027 zh
"""内容：声明指定XZ2参考模型、混合专家策略、HIM命令及十九项奖励。"""

import math
from dataclasses import dataclass

from ...common.supermimic.base_config import BaseConfig
from ...common.supermimic.config import SuperMimicConfig


class XZ2SuperMimicCfg(BaseConfig):
    """XZ2训练配方，保留来源算法超参数并使用本地机器人资产。"""

    algorithm = "moe_history"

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
        wm_batch: int = 2048
        wm_updates: int = 5
        imag_batch: int = 2048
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
        lr_decay_iterations: int = 10000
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
        # [ang_vel(3), gravity(3), command(3), joint_pos(12), joint_vel(12), prev_action(12)]
        num_observations = 45
        num_obs = num_observations * num_obs_history
        # physical state is 126D after aggregating leg-contact history to one scalar.
        num_critic_obs = 261
        num_privileged_obs = num_critic_obs

    class experiment:
        """声明步态相位观测与想象端接触来源。"""

        contact_source = "model"  # 想象端默认使用受监督接触概率；height可显式选择足高近似对照。
        actor_phase = False  # CTS-MoE策略观测保持45维，不拼接步态相位。

    class sim:
        """平地和粗糙地形共用的仿真预算；物理步长以秒计。"""

        nconmax = None
        njmax = 300
        broadphase = "nxn"
        solver = "cg"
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

            base_ang_vel = 0.2  # rad/s；观测项再乘0.25。
            projected_gravity = 0.05
            joint_pos = 0.03  # rad。
            joint_vel = 2.0  # rad/s；观测项再乘0.05。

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

        stiffness = {"hip": 35.5, "thigh": 35.5, "shank": 35.5}
        damping = {"hip": 1.8, "thigh": 1.8, "shank": 1.8}
        effort_limit = {"hip": 31.7, "thigh": 31.7, "shank": 31.7}
        armature = {"hip": 0.025392063, "thigh": 0.025392063, "shank": 0.025392063}
        action_scales = {"hip": 0.25, "thigh": 0.25, "shank": 0.25}
        decimation = 4
        soft_joint_pos_limit_factor = 0.9
        delay_min_lag = 0
        delay_max_lag = 4
        delay_hold_prob = 0.5
        delay_update_period = 10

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

    class stance:
        """Static compensation calibrated for HIM's 0.306 m stance."""

        precompensation = {
            "FL_hip_joint": -0.087352,
            "FL_thigh_joint": 0.005355,
            "FL_shank_joint": 0.188226,
            "FR_hip_joint": 0.079653,
            "FR_thigh_joint": 0.002688,
            "FR_shank_joint": 0.172617,
            "RR_hip_joint": 0.078949,
            "RR_thigh_joint": 0.006271,
            "RR_shank_joint": 0.175870,
            "RL_hip_joint": -0.085212,
            "RL_thigh_joint": 0.003527,
            "RL_shank_joint": 0.185149,
        }

    class terrain:
        """Ri-5036 HIM地形；难度采用XZ2 HIM行走表现课程。"""

        mode = "flat"
        seed = None
        patch_size_m = (8.0, 8.0)
        core_rows = 6
        num_cols = 20  # 参考值；MjLab课程模式按八种子地形实际生成八列。
        # HIM 的实体梯形坡面参数。
        slope_start_x = 1.6
        slope_height_range = (0.06, 0.36)
        slope_angle_range = (10.0, 40.0)
        slope_deck_length = 0.8
        # 按难度从易到难插值，台阶面由 0.35 m 收窄到 0.25 m。
        stairs_step_width_range = (0.35, 0.25)
        outer_flat_width_m = 20.0
        max_init_level = 0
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
        push_interval_s = (5.0, 6.0)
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
        zero_probability_start = 0.1
        zero_probability_end = 0.1
        zero_probability_iterations = 1
        resampling_time = (4.0, 12.0)
        heading_command = True
        heading_range = (-3.14, 3.14)
        heading_control_stiffness = 0.5
        rel_heading_envs = 1.0
        rel_standing_envs = 0.1
        # HIM uses a 10% forward-only sample on broad terrain. Narrow obstacle
        # tiles are marked in context and always receive a forward command.
        rel_forward_envs = 0.10
        forward_only_speed_range = (0.5, 1.0)

    class reward:
        """按 quadruped_supermimic-main 配置奖励，不含步态、姿态和腾空时间项。"""

        tracking_linear_frame = "body"
        tracking_linear_variance = 0.25
        tracking_angular_variance = 0.25
        base_height_x_range = (-0.2, 0.2)
        base_height_y_range = (-0.15, 0.15)
        stand_still_command_threshold = 0.1
        hip_pos_stand_command_threshold = 1.0e-3
        joint_pos_stand_command_threshold = 1.0e-3
        hip_pos_stand_still_scale = 20.0
        joint_pos_stand_still_scale = 20.0
        foot_slip_command_threshold = 0.1
        stumble_ratio = 5.0
        leg_collision_force_threshold = 10.0
        hip_pos_command_threshold = 0.1
        soft_landing_command_threshold = 0.1
        fall_angle = math.radians(70)
        fall_softness_deg = 5.0

        # 供接触状态、critic特征和想象端软接触使用，不直接构成奖励项。
        contact_height = 0.035
        contact_softness = 0.005

        class gait:
            """接触状态和critic特征依赖的步态时钟，不产生奖励项。"""

            period = 0.6
            offsets = {"FL": 0.5, "FR": 0.0, "RR": 0.5, "RL": 0.0}
            stance_fraction = 0.56
            command_threshold = 0.1
            contact_height = 0.035
            contact_softness = 0.005

        class scales:
            track_linear_velocity = 2.0
            track_angular_velocity = 1.0
            is_terminated = -100.0
            action_rate_l2 = -0.1
            joint_pos_limits = -10.0
            body_ang_vel = -0.05
            lin_vel_z = -2.0
            body_orientation_l2 = -0.2
            smoothness = -0.01
            foot_slip = -0.1
            joint_acc_l2 = -3.0e-7
            joint_power = -1.5e-5
            stumble = -0.1
            joint_torques_l2 = -2.0e-5
            leg_collision = -0.5
            angular_momentum = -0.025
            hip_pos_penalty_l1 = -0.05
            joint_pos_penalty_l1 = -0.01
            soft_landing = -3.0e-3

