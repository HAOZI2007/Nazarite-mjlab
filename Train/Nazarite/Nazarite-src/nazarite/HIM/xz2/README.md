# XZ2 HIM

此目录独立复制 `Nazarite-HIM-Complex-Terrain-XZ1` 的训练配方，注册任务为
`Nazarite-HIM-Complex-Terrain-XZ2`。环境和 PPO 配置不继承或调用 XZ1/Go2
任务工厂；地形、课程、接触检测、终止观测和诊断也有本地副本。底层 HIM
网络、优化器、runner 及通用 MDP 函数使用项目公共实现。

- `env_cfg.py`：环境、奖励、随机化、时序、关节目标限位。
- `rl_cfg.py`：独立 actor、critic、HIM estimator 和 PPO 参数。
- `terrain.py`、`obstacles.py`：本地地形生成。
- `course.py`、`contacts.py`：课程、命令、接触判断。
- `terminal_observations.py`、`metrics.py`：终止监督及关节诊断。
- `../../config/robot_config/xz2_cfg.py`：电机和资产配置。
- `../../../../MJCF-Manager/Robots/XZ2/xmls/xz2.xml`：模型入口。

物理步长为 **0.005 s**，`decimation=4`，控制周期为 **0.020 s（50 Hz）**。
执行器延迟为 0–3 个物理子步（0–15 ms）；观测延迟仍为 0–2 个控制步。
接触历史按物理时间换算：腿部 8 步、躯干 40 步，躯干负载阈值为 30 步。

模型保留上一轮统一后的 link 轴、质量、惯量、关节范围和原生碰撞体。
为了匹配训练的 base height、扫描和 reset 约定，将根坐标原点平移至四个
髋关节的中点，并同步换算直属几何/质心/link 位置；这是坐标表达的平移，
不改变机器人结构。零位时各 link 均为 X 前、Y 左、Z 上。关节顺序调整为
FL、FR、RR、RL，并在足端球心增加同序站点，补齐 IMU 传感器。

电机参数与 XZ1 相同：扭矩 31.7 N·m、输出惯量 0.025392063、髋/大腿
PD 32.5/1.9、小腿 PD 35.5/1.8。零动作目标直接使用 XZ2 默认关节角。
HIM 将网络动作限制在 ±10，按 0.25 缩放并加默认角，再按 XZ2 XML 的
12 组关节范围裁剪目标。动作历史保留缩放前的裁剪动作。旧补偿版模型需重新训练。

从 `Train/Nazarite` 执行：

```bash
uv run --no-sync --project mjlab train Nazarite-HIM-Complex-Terrain-XZ2
uv run --no-sync --project mjlab play Nazarite-HIM-Complex-Terrain-XZ2 \
  --checkpoint-file logs/rsl_rl/xz2_him_complex/<run>/model_<iteration>.pt
```

日志默认独立写入 `logs/rsl_rl/xz2_him_complex/`。任务默认从头训练，未加载
XZ1 权重。与 XZ1 一样，训练时足端摩擦系数仍会执行域随机化，XML 中的
GO2 摩擦参数是基础值。
