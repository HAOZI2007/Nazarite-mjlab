# XZ2 HIM

此目录独立复制 `Nazarite-HIM-Complex-Terrain-XZ1` 的训练配方，注册任务为
`Nazarite-HIM-Complex-Terrain-XZ2`。环境和 PPO 配置不继承或调用 XZ1/Go2
任务工厂；地形、课程、接触检测、终止观测和诊断也有本地副本。底层 HIM
网络、优化器、runner 及通用 MDP 函数使用项目公共实现。

- `env_cfg.py`：环境、奖励、随机化、时序、站姿补偿。
- `rl_cfg.py`：独立 actor、critic、HIM estimator 和 PPO 参数。
- `terrain.py`、`obstacles.py`：本地地形生成。
- `course.py`、`contacts.py`：课程、命令、接触判断。
- `terminal_observations.py`、`metrics.py`：终止监督及关节诊断。
- `../../config/robot_config/xz2_cfg.py`：电机和资产配置。
- `../../../../MJCF-Manager/Robots/XZ2/xmls/xz2.xml`：模型入口。

物理步长为 **0.005 s**，`decimation=4`，控制周期为 **0.020 s（50 Hz）**。
执行器命令延迟以本次辨识的 **0 ms** 为中心，在 0–1 个物理子步（0–5 ms）内随机；
观测延迟仍为 0–2 个控制步。
接触历史按物理时间换算：腿部 8 步、躯干 40 步，躯干负载阈值为 30 步。

训练配置会读取仓库根目录的
`logs/real2sim/xz2_chirp_006_bounded/xz2_training_parameters.json`，并以辨识出的
armature、粘性阻尼、干摩擦和编码器偏置为中心，在参数包给出的窄范围内随机化；
命令延迟在辨识值附近随机一个物理子步。参数包放在其他位置时，可用
`XZ2_REAL2SIM_PARAMETERS=/path/to/xz2_training_parameters.json` 指定。新增的
`mechanical_power` 惩罚计算正机械功率，作为能耗代理；目前模型没有 IM6014 绕组
电阻和电机常数，因此它不等同于完整的电气铜损模型。
actor 的关节位置观测使用带辨识偏置的编码器读数；critic 和 estimator 目标保留无偏置
仿真真值。play 模式固定使用辨识中心参数，并关闭其余训练用动力学随机化，便于复现拟合
后的仿真对象。

模型保留上一轮统一后的 link 轴、质量、惯量、关节范围和原生碰撞体。
为了匹配训练的 base height、扫描和 reset 约定，将根坐标原点平移至四个
髋关节的中点，并同步换算直属几何/质心/link 位置；这是坐标表达的平移，
不改变机器人结构。零位时各 link 均为 X 前、Y 左、Z 上。关节顺序调整为
FL、FR、RR、RL，并在足端球心增加同序站点，补齐 IMU 传感器。

电机参数与 XZ1 相同：扭矩 31.7 N·m、输出惯量 0.025392063、髋/大腿
PD 32/1.9、小腿 PD 35/1.8。XZ2 的初始关节角和静态 PD 补偿按自身几何
校准，不能沿用 XZ1 的补偿表。目标髋中心高度为 0.30 m。

从 `Train/Nazarite` 执行：

```bash
uv run --no-sync --project mjlab train Nazarite-HIM-Complex-Terrain-XZ2
uv run --no-sync --project mjlab play Nazarite-HIM-Complex-Terrain-XZ2 \
  --checkpoint-file logs/rsl_rl/xz2_him_complex/<run>/model_<iteration>.pt
```

日志默认独立写入 `logs/rsl_rl/xz2_him_complex/`。任务默认从头训练，未加载
XZ1 权重。与 XZ1 一样，训练时足端摩擦系数仍会执行域随机化，XML 中的
GO2 摩擦参数是基础值。
