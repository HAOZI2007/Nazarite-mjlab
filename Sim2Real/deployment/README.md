# XZ2-HIM 实机部署

部署入口是 C++ 版 XZ2-HIM 控制器，控制周期 20 ms（50 Hz）。代码按职责分层：
`configs/` 保存设备与安全参数，`include/deployment/` 定义接口和 XZ2 参数，`src/`
存放模型、配置、控制、硬件循环和日志实现，`load_model/` 保存 ONNX，
`calibration/` 保存电机坐标标定，`tests/` 验证控制器和硬件通信流程。
IMU、IM6014、四路串口和手柄驱动复用 `../xz1/` 中的通用硬件模块。

## 编译和模型检查

在 `Sim2Real` 目录执行。需要 CMake 3.16 以上、C++17 编译器和 ONNX Runtime C++ SDK。

```bash
cd /home/haozi/桌面/Nazarite-mjlab/Sim2Real
cmake -S deployment -B deployment/build -DCMAKE_BUILD_TYPE=Release \
  -DONNXRUNTIME_ROOT="$PWD/sdk/onnxruntime-linux-x64-1.31.1"
cmake --build deployment/build -j2
ctest --test-dir deployment/build --output-on-failure
./deployment/build/xz2_him_deploy --help
```

已配套放入 `load_model/xz2_him.onnx`，来源为
`Train/Nazarite/logs/rsl_rl/xz2_him_complex/2026-12-03_09-18-08/policy.onnx`，
SHA-256 为 `c8d942fb8ed9b748a5f4c196c829d183ee3c03139556154c9334a5b0e1d644fc`。
程序启动时会核对模型输入输出形状和 HIM 训练元数据；不匹配会拒绝运行。

先在不连接硬件的模拟模式检查模型推理和控制流程：

```bash
./deployment/build/xz2_him_deploy --mock --auto-start --seconds 12
```

该模式走完站立、HIM 接管和 50 Hz 推理，但模拟器没有机器人动力学，不能证明实机安全。

## 机器人参数和观测

关节按模型 action 顺序排列：`FL, FR, RR, RL`，每条腿依次为 `hip, thigh, shank`，
电机 ID 为 0–11。模型输入 `[1,282]`，输出 `[1,12]`；观测是 6 帧、每帧 47 项，
当前帧放在最前。控制周期 0.02 s，步态相位周期 0.6 s。

XZ2 使用的关节初始姿态、动作偏置和 XML 限位独立写在
`include/deployment/xz2_profile.hpp`。动作尺度每关节为 0.25；髋/大腿增益为
Kp 32、Kd 1.9，小腿增益为 Kp 35、Kd 1.8。站立命令默认使用 XZ2 训练时的动作偏置，
其中含静态负载补偿。不要把 XZ1 的补偿角或限位参数复制到 XZ2 配置。

## 实机配置

编辑 `configs/xz2_him.conf` 后重启即可生效，无需重新编译。文件里的设备路径当前按
已确认的 XZ1 接法填写：四路 RS-485 依次为 FL、FR、RR、RL，ID 与 action index 一致；
IMU 使用 `/dev/ttyUSB4`。建议把这些路径换成 `/dev/serial/by-id/` 稳定设备名，避免
插拔后编号变化。FTDI 每路 `latency_timer` 应设成 1 ms。

IMU 配置沿用 XZ1：陀螺仪输入为 deg/s 并转换成 rad/s，安装旋转默认为单位四元数，
IMU 四元数默认为 body→world 的 wxyz。确认 XZ2 实物安装方向确实相同；水平静止时，
程序计算的投影重力应约为 `(0,0,-1)`。不符合时先调整设备路径、方向四元数或四元数
反转设置，不要启动电机控制。

网页标定导出的 TXT 放到 `calibration/motor_offsets.txt`。标定应覆盖 ID 0–11，方向和
XML 参考角都必须填写并冻结。换过电机、编码器参考或接线映射后，重新检查标定。
坐标换算为：

```text
q_xml = sign × q_motor + offset
dq_xml = sign × dq_motor
q_motor_target = sign × (q_xml_target − offset)
```

电机反馈和目标都是减速器输出轴弧度，不再乘减速比。

手柄命令为 `vx, vy, yaw_rate`，限幅在 `command.max` 中设置。前两项单位 m/s，
第三项单位 rad/s，训练范围默认都是 ±1。摇杆输入先归一化，再按这些物理量上限缩放。

## 启动顺序

1. 先运行 `--check`，核对模型、配置和标定文件。不会打开设备。

   ```bash
   ./deployment/build/xz2_him_deploy --check
   ```

2. 接好硬件后运行 `--dry-run`。读取真实关节、IMU、手柄状态并做 ONNX 推理，只发送
   STOP 帧，不会使能电机。先检查 CSV 和终端输出中的传感器方向、角度、命令及频率。

   ```bash
   ./deployment/build/xz2_him_deploy --dry-run --seconds 30
   ```

3. 首次使能前，将机身安全支撑或吊起，清空运动范围，确认急停可用。随后运行：

   ```bash
   ./deployment/build/xz2_him_deploy --run
   ```

程序启动后保持待机。按 `1` 或手柄 Start 开始站立；站稳后按 `2` 或 A 键进入 HIM。
摇杆在站立和接管时必须回中。空格、`q`、Esc、手柄 B/Back 或 Ctrl+C 会尝试发送 STOP
并退出。STOP 会释放电机保持力矩，必须由支撑或急停保证机器人安全。

站立流程先在当前关节角渐增增益，再用同步五次轨迹移到 XZ2 站立目标，之后等待姿态和
速度稳定。此流程不是趴卧起身规划器，也不保证足端路径无碰撞。`stand.expected_pose`
表示承重后预期反馈，不等同于包含补偿的 `stand.target`；当前值是训练初始姿态，必须
在受支撑条件下确认实际承重姿态，再调整到位判据。

## 保护和日志

控制循环检查 IMU 和反馈新鲜度、关节范围、倾斜角、速度、目标变化、跟踪误差和估算
PD 力矩。连续调度超时、输入失联或目标越界时会停止发命令并尽力向电机发送 STOP。
这些主机保护不等同于驱动器固件的电流/力矩限制；通信中断时也无法保证 STOP 到达。

CSV 默认写到 `output/xz2_control.csv`，每次运行覆盖旧文件。记录关节反馈、目标、
动作、IMU/输入状态和循环耗时。普通 Linux 是软实时系统，必须在部署小电脑上实测
四路串口 50 Hz、周期抖动和整机承重行为。

## 搬到部署电脑

复制整个 `Sim2Real/`（包含 `deployment/load_model/xz2_him.onnx`、SDK 和标定 TXT），
在目标电脑重新执行上方 CMake 命令。不要复制旧 `build/` 目录；它包含生成时电脑的
绝对路径。
