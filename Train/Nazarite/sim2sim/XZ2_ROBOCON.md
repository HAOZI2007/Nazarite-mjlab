# XZ2 HIM / Robocon2027

默认加载 2026-12-17 XZ2 HIM 训练的 `model_86000.pt`，可用同一目录的
`policy.onnx` 验证导出策略。仿真使用 `sim2sim/assets/Robocon2027.xml` 和
`MJCF-Manager/Robots/XZ2/xmls/xz2.xml`，控制频率 50 Hz、物理频率 200 Hz。
XZ2 机器人参数、观测历史、关节顺序和静态 PD 补偿均按这次训练保存的配置设置。

从仓库根目录启动：

```bash
./Train/Nazarite/run_xz2_robocon.sh
```

左摇杆控制前进和横移，右摇杆 X 控制转向；Start 或键盘 R 复位。没有手柄时
会自动启用键盘：W/S 前后移动，A/D 左右平移，左右方向键转向。松开按键即停止。
默认出生点为 `(0, 0, 0.306)`，朝向 +X；指令限幅默认各为 ±1，平移单位 m/s，
转向单位 rad/s。关闭 MuJoCo 窗口退出。

```bash
./Train/Nazarite/run_xz2_robocon.sh --max-vx 0.5 --max-vy 0.3 --max-yaw 0.5
./Train/Nazarite/run_xz2_robocon.sh --list-gamepads
./Train/Nazarite/run_xz2_robocon.sh --gamepad-device /dev/input/event21
```

从其他 checkpoint 或 ONNX 导出运行：

```bash
./Train/Nazarite/run_xz2_robocon.sh \
  --policy /home/haozi/桌面/Nazarite-mjlab/Train/Nazarite/logs/rsl_rl/xz2_him_complex/2026-12-17_18-51-21/policy.onnx
```

无窗口固定指令运行（在 `Train/Nazarite` 下执行）：

```bash
/home/haozi/miniforge3/envs/mjlab_env/bin/uv run --no-sync \
  python -m sim2sim.xz2_him --headless --duration 10 --vx 0.3
```

策略输入为 47 维观测、6 帧历史，共 282 维；输入顺序为当前帧在前。关节顺序为
FL、FR、RR、RL，每腿 hip/thigh/shank。动作目标为 `ACTION_OFFSET + 0.25 * action`；
髋/大腿 PD 为 32.5/1.9，小腿为 35.5/1.8，力矩上限 31.7 N·m，armature 为
0.025392063。该 sim2sim 不注入训练中的观测噪声、延迟或执行器随机延迟。

当前已验证 checkpoint 和 ONNX 导出动作一致、控制参数匹配训练配置，以及
Robocon 场景内无窗口短时运行。完整赛道通过和实物手柄操作仍需现场评估。
