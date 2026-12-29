# XZ2 SuperMimic PROOF

本任务将 quadruped_supermimic-parkour 的高程图教师、跑酷训练和深度视觉蒸馏迁入 Nazarite。使用本地 MjLab、XZ2 MJCF 和独立训练器，无需原仓库、Go2 模型或预训练权重。任务名通过本目录的 [任务表](xz2/config/train_cfg.py) 分发，直接使用下方入口。

## 快速验证

在仓库根目录进入训练项目。已有同步好的环境可直接运行命令。首次安装或依赖变化时执行 `uv sync --locked`。重新生成地形需要锁文件中的 rtree。

~~~bash
cd Train/Nazarite
TRAIN=Nazarite-src/scripts/train_xz2_supermimic_proof.py
PROOF=Nazarite-src/nazarite/NZ-tasks/Supermimic-proof
uv run --no-sync python "$TRAIN" --help
uv run --no-sync python "$TRAIN" Nazarite-XZ2-SuperMimic-Proof-Parkour \
  --task-config "$PROOF/xz2/config/smoke.json" --device cuda:0
~~~

[smoke.json](xz2/config/smoke.json) 用 20 个环境跑 1 轮，缩小回放、批次和想象长度，关闭编译与 CUDA Graph，保留网络宽度。用于检查仿真、反传和存盘。正式训练请从默认配置开始，避免把小批次预算随快照带入后续阶段。教师和学生各阶段默认使用 1024 个环境，每阶段最多 100000 轮，每 500 轮保存。教师使用 512 个想象起点和 32 步想象，显存需求较高。可用 `--num-envs`、`--imag-microbatch`、`--critic-microbatch` 调整资源用量。

教师沿用 SuperMimic-Moe 的采样比例。每轮平均采集 2560 条真实转移，世界模型更新 5 次，每次 512 个窗口，想象步数为真实步数的 6.4 倍。Flat 的基础学习率在 40000 轮内余弦衰减至初始值的 3%，Rough 与 Parkour 在 60000 轮内衰减至 10%，随后保持下限。学生保留原蒸馏学习率与 500 轮热身。

## 从教师到视觉学生

以下命令沿用上面的工作目录和变量。每次训练都会打印输出目录，请将示例中的目录名替换成实际名称。移动检查点时一并保留同目录的 `task_config.json`。

~~~bash
# 1. Rough 教师。调试平地时可将末尾的 Rough 换成 Flat。
uv run --no-sync python "$TRAIN" Nazarite-XZ2-SuperMimic-Proof-Rough \
  --device cuda:0 --max-iterations 100000 --save-interval 500

# 2. 用第一阶段参数初始化 Parkour 教师。
ROUGH=logs/supermimic_proof/xz2_supermimic_proof/粗糙地形实验目录/model_100000.pt
uv run --no-sync python "$TRAIN" Nazarite-XZ2-SuperMimic-Proof-Parkour \
  --resume "$ROUGH" --device cuda:0 --max-iterations 100000 --save-interval 500

# 3. 冻结 Parkour 教师，训练深度视觉学生。
TEACHER=logs/supermimic_proof/xz2_supermimic_proof/parkour/跑酷实验目录/model_100000.pt
uv run --no-sync python "$TRAIN" Nazarite-XZ2-Proof-Distill-Parkour \
  --teacher-checkpoint "$TEACHER" --device cuda:0 --max-iterations 100000
STUDENT=logs/proof_distill/xz2_parkour_rssm/学生实验目录/student_100000.pt
~~~

- 教师使用 `--resume` 加载网络和优化器，默认从第 1 轮开始。跨阶段时根据任务名切换地形、指令、重置、奖励和随机化。保留第一阶段的网络和训练预算。
- 同阶段续训添加 `--resume <检查点> --continue-run True --max-iterations <目标总轮数>`。教师会重新采集回放，仿真状态和随机数流重新开始。学生续训还需保留 `--teacher-checkpoint` 并传入原教师。
- `--task-config` 显式指定配置来源，优先于自动读取检查点旁的快照。局部 JSON 覆盖默认值。局部配置省略地形模式时采用命令行任务的默认配方。旧快照会保留原实验的训练预算。
- 教师格式为 `xz2_supermimic_proof_teacher_v1`，学生为 `xz2_proof_depth_student_v1`。旧 Go2 及其他任务格式的检查点不能直接续训。可选外部采集驱动默认关闭。

## 网络、奖励与课程

| 模块 | 主要实现 |
| --- | --- |
| [教师策略](common/supermimic/policy.py) | 本体历史 10 × 45 和当前高程图 9 × 18 分别编码为 32 维。本体潜变量前三维监督机身速度。外感知掩码作用于高程特征，策略利用左右镜像输出 12 维动作。Actor 和 Critic 隐藏层均为 512、256、128。 |
| [世界模型](xz2/rl/world_model.py) 与 [想象训练](common/supermimic/imagine.py) | 以 411 维输入预测 97 维物理转移和 5 维绊脚、小腿接触事件。独立事件头预测机身接触。真实采集写入回放，先拟合动力学，再从回放起点进行可微想象和策略、价值更新。 |
| [奖励](xz2/mdp/reference_rewards.py) | [Flat 和 Rough](xz2/config/xz2_reference_supermimic_config.py) 共用 24 项，包括速度、站立、姿态、关节、功率和足端约束。[Parkour](xz2/config/xz2_parkour_config.py) 使用 29 项，包含卡住、绕行、足端体积点穿透和直行偏航等约束。 |
| [课程](xz2/mdp/curriculums.py) | 按真实回合表现升降地形等级。Rough 对照实际位移和命令位移，Parkour 超过半块地形升级，未升级且距离低于目标一半时降级。指令范围按地形族设定，特殊障碍以向前通行为主。 |
| [物理随机化](xz2/xz2_supermimic_env_cfg.py) | 基础摩擦、编码器偏置、质心和控制延迟。Parkour 还随机化机身质量、肢体质量与惯量、PD 增益、关节摩擦与附加惯量，每 10 秒施加水平速度扰动。 |
| [视觉学生](common/proof_distill/models.py) 与 [蒸馏](common/proof_distill/distiller.py) | 两帧深度经 CNN 和确定性 RSSM 生成视觉特征，配合不确定度和迟滞门控。默认前 500 轮由教师控机，之后学生控机并在线获取教师标签。每轮采集 24 步，更新 5 遍。损失包含动作、潜变量、负对数似然和门控监督。 |

## 播放、教师评估和导出

~~~bash
PLAY=Nazarite-src/scripts/play_xz2_supermimic_proof.py
EXPORT=Nazarite-src/scripts/export_xz2_supermimic_proof.py
uv run --no-sync python "$PLAY" Nazarite-XZ2-SuperMimic-Proof-Parkour \
  --checkpoint-file "$TEACHER" --num-envs 20 --viewer viser
uv run --no-sync python "$PLAY" Nazarite-XZ2-Proof-Distill-Parkour \
  --checkpoint-file "$STUDENT" --num-envs 1 --viewer viser
uv run --no-sync python Nazarite-src/scripts/evaluate_xz2_supermimic_proof.py \
  Nazarite-XZ2-SuperMimic-Proof-Parkour --checkpoints "$TEACHER" \
  --suite traverse --levels 0 3 5 --seeds 0 1 2 --output logs/xz2_proof_evaluation.json
uv run --no-sync python "$EXPORT" "$TEACHER" exports/xz2_proof_teacher
uv run --no-sync python "$EXPORT" "$STUDENT" exports/xz2_proof_student
~~~

教师导出 `policy.pt`（TorchScript）和 `policy.onnx`，输入为本体历史、高程和可见性掩码。学生可用合并的 `policy.onnx`，或拼接 `depth_encoder.onnx` 和 `actor.onnx`。按时间从旧到新传入历史。每步回传 `deter_out`、`stoch_out` 和 `gate_open_out`，回合重置时按环境清零这三项，并用首帧填充本体历史。两类导出都带 `policy.json`，含张量形状、关节顺序、默认角、缩放与限位。

## XZ2 适配边界

- [机器人配置](../../config/robot_config/xz2_cfg.py) 提供 MJCF、默认姿态和关节限位。[运动学](xz2/mdp/reference_kinematics.py) 读取固定足连杆和足端 site。四腿顺序为 FL、FR、RR、RL，每腿为 hip、thigh、shank。
- [控制](xz2/robot.py) 使用 5 ms 物理步，4 步更新一次动作，延迟 0 至 3 个物理步。速度上限 15 rad/s，力矩上限 31.7 N·m。逐腿 Kp 为 32.5、32.5、35.5，Kd 为 1.9、1.9、1.8。动作缩放沿用 SuperMimic-Moe 的 0.25、0.5、0.5。部署时按元数据缩放、加默认角并裁剪至 XML 限位。
- [相机配置](xz2/config/xz2_distill_config.py) 暂用上游 D435i 的仿真安装值，相对 base_link 的光心为 (0.334, 0.017, 0.089) m，向下俯视 30°。仿真相机以 20 Hz 更新，选取间隔 0.1 秒的两帧，裁剪后为 2 × 23 × 44。上机前需按 XZ2 实际安装重新标定，并验证关节映射与控制参数。

## 地形与回归测试

内置 [seed 17 资产](assets/terrains/proof_parkour_17.npz) 与上游文件逐字节一致，含 9 类地形、10 个难度等级、20 列。下方命令写入独立文件。当前环境重建时碰撞地形、出生点和难度一致，虚拟锐边的排列与个别分段存在差异。训练默认读取内置资产。使用自定义资产时将 `terrain.asset_path` 设为绝对路径或相对于本任务目录的路径。

~~~bash
uv run --no-sync python -m nazarite.NZ-tasks.Supermimic-proof.tools.build_proof_parkour_terrain \
  --seed 17 --output /tmp/xz2_proof_parkour_17.npz
uv run --no-sync pytest -c mjlab/pyproject.toml "$PROOF/tests" -q -p no:cacheprovider
~~~

测试包括地形、MJCF 足端位置与速度、跨阶段切换、部署数值一致性、盲走门控和 GPU 训练播放。没有 CUDA 时跳过 GPU 集成测试。短训练仅用于验证代码路径，策略性能需通过完整训练及独立评估确认。

原仓库 [MIT 许可](LICENSE)、[算法来源记录](common/supermimic/NOTICE-upstream.md)、[上游任务记录](xz2/NOTICE-upstream.md) 和各模块许可证随代码保留。来源记录中的 Go2、旧目录及检查点信息描述上游版本。
