# XZ2-HIM 实机部署

部署入口是 C++ 版 XZ2-HIM 控制器，控制周期 20 ms（50 Hz）。代码按职责分层：
`configs/` 保存设备与安全参数，`include/deployment/` 定义接口和 XZ2 参数，`src/`
存放模型、配置、控制、硬件循环和日志实现，`models/` 保存 ONNX，
`calibration/` 保存电机坐标标定，`tests/` 验证控制器和硬件通信流程。
IMU、IM6014、四路串口和手柄驱动复用 `../hardware/` 中的通用硬件模块。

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

已配套放入 `models/xz2_him.onnx`，来源为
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

以上增益是模型训练基准。实机增益现在通过配置 `motor.kp`、`motor.kd`（各 12 项）
及 `motor.kp_scale`、`motor.kd_scale` 设置，起身和策略共用同一套；倍率可大于 1，
启动时检查最终值是否符合 IM6014 协议。不需要修改训练参数或 ONNX 元数据。
调参方法、正常趴下、阻尼及保护说明见 [操作与保护](docs/operation_and_safety.md)。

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
程序启动时还会用每个 ID 的首个新鲜反馈自动选择唯一的 `2π` 等价角度，使校准后的
关节角落入对应 XML 限位，并在终端打印 `angle_branch id=... turns=... q_rad=...`。
若没有范围内候选，则选离范围最近的分支，保留真实超限值用于告警，不会将测量值
改成边界值。
本次运行会固定该圈数；反馈和电机目标转换共用同一圈数，避免只修正读数却让电机目标
落到另一圈。如果有多个候选或最近分支完全等距，仍报错并停止，需检查偏置、方向、
ID 映射和机械姿态，避免任意选错编码器参考。
该处理只修正整圈分支，不会放宽关节限位，也不会修复小于一圈的零点误差。

当前仓库没有真实的 `motor_offsets.txt`，所以 `--check` 会在读取标定文件时失败，
`--dry-run` 和 `--run` 也不能启动。还需把配置中的串口改成目标电脑上的稳定设备路径，
核对 IMU 坐标变换，并在安全支撑下测量 `stand.expected_pose`。软件已包含完整 50 Hz
控制和硬件接口，但这些实机参数尚未由 XZ2 实物验证。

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

   若想定位哪一个关节的当前角度或单步策略目标越过 XML 范围，运行一次只读诊断：

   ```bash
   ./deployment/build/xz2_him_deploy --diagnose
   ```

   该模式读取 12 个电机和 IMU 的新鲜状态，使用零速度命令推理一次，逐 ID 打印反馈角、
   策略目标和 XML 上下限；不会发送位置目标或使能电机。它反映运行瞬间的姿态，悬空姿态
   下的策略目标越界不能直接代表站立后的策略目标。

3. 首次使能前，将机身安全支撑或吊起，清空运动范围，确认急停可用。随后运行：

   ```bash
   ./deployment/build/xz2_him_deploy --run
   ```

程序启动后保持待机。按 `1` 或手柄 X 键开始站立；站稳后按 `2` 或 Y 键接管 HIM。
摇杆在站立和接管时必须回中。按 `3`／手柄 A 正常趴下，按 `4`／手柄 RB 进入阻尼；
手柄按键按配置中的实际码值识别。空格、`q`、Esc、手柄 B/Back 或 Ctrl+C 会尝试发送 STOP
并退出。STOP 会释放电机保持力矩，必须由支撑或急停保证机器人安全。

### 摇杆有效，但 X/Y/B 没有响应

摇杆和按键是不同的 evdev 事件。物理按键印字不保证与默认 Linux 按键码相同，
不能通过摇杆有效就认为 X/Y/B 映射正确。先退出部署，在 `Sim2Real/` 下运行：

```bash
./hardware/build/gamepad_test --list
./hardware/build/gamepad_test /dev/input/eventX --buttons
```

把 `eventX` 换成部署配置 `gamepad.device` 使用的实际设备。此工具只读手柄，
不会打开电机。依次单独按下并松开物理 X、Y、B、Back、A、RB，记录 `value=1` 对应的
`code`；`value=0` 是松开，`value=2` 是重复。它同时打印默认映射识别到的
`stand/policy/stop`，不会每 20 ms 刷零值。如果只有一个设备候选，也可直接运行
`./hardware/build/gamepad_test --buttons`。

在小电脑现有配置中添加或修改（不要重复添加同名键）：

```ini
gamepad.button_stand = 307
gamepad.button_policy = 308
gamepad.button_stop = 305
gamepad.button_back = 314
gamepad.button_down = 304
gamepad.button_damping = 311
```

以上 X/Y/B 是用户已测得的码，Back/A/RB 仍需实测确认。六个码必须不同。
不要猜测互换 X/Y，也不要把一个按键同时映射到多个动作。旧配置不添加这些键时
继续使用原默认映射。如果测试中完全没有 `button` 输出，需要检查手柄工作模式
或其他 event 节点，不能仅靠改码值解决。启动部署时会打印手柄设备及六个映射码，
`gamepad.device=none` 则明确打印手柄已关闭。

先用 `--dry-run --seconds 15` 验证手柄 B/Back 能使程序提前退出，该模式只发 STOP，
不使能电机；确认后再测试 X 起身及 Ready 后 Y 接管。Y 在 Ready 之前不会接管。

迁移这次改动时更新 `hardware/remote_control/evdev_gamepad.hpp`、
`hardware/remote_control/evdev_gamepad.cpp`、`hardware/remote_control/gamepad_test.cpp`、
`deployment/include/deployment/config.hpp`、`deployment/src/config/config.cpp` 和
`deployment/src/io/operator_input.cpp`。保留小电脑的模型、标定及原配置，手动按实测
码值修改按键配置。在小电脑 `Sim2Real/` 下重新编译两个构建目录：

```bash
cmake --build hardware/build --target gamepad_test -j2
cmake --build deployment/build --target xz2_him_deploy -j2
```

站立流程先在当前关节角渐增增益，再用同步五次轨迹移到 XZ2 站立目标，轨迹速度上限
配置为 5 rad/s、加速度上限为 1 rad/s²，最短时长为 3 s，之后等待姿态和
速度稳定。此流程不是趴卧起身规划器，也不保证足端路径无碰撞。`stand.expected_pose`
表示承重后预期反馈，不等同于包含补偿的 `stand.target`；当前值是训练初始姿态，必须
在受支撑条件下确认实际承重姿态，再调整到位判据。

## 保护和日志

控制器将策略请求限制在可执行范围，再检查真实状态和故障。以下超限不再直接
触发 STOP：

| 情况 | 当前处理 |
| --- | --- |
| 策略目标超出 XML 关节限位 | 将目标限幅到该关节的 XML 上下限 |
| 目标变化过快 | 按两个速度上限的较小值逐周期限速，继续逼近请求 |
| 目标与反馈存在跟踪误差 | 连续超阈值后告警、记录，不触发 STOP |
| roll／pitch 超限 | 分轴窗口检测，只告警、记录 |
| 反馈关节角／速度超限 | 只告警、记录；策略输入副本限幅，原始测量保留 |
| 估算 PD 力矩／电机反馈力矩超限 | 只告警、记录，继续执行，不缩减 P/D |

限幅后再进行接管混合、限速及 PD 力矩估算告警，最终目标对应的动作送回模型历史观测。
50 Hz 下，`safety.max_target_speed = 10` 且 `safety.max_joint_speed = 15` 表示每周期
最多变化 0.2 rad；取两者较小值。实际速度超限只告警，策略速度输入截断到 ±15 rad/s，
策略关节角输入截断到 XML 范围。原始反馈不修改，不能靠截断软件数值保证实际运动
已受限。HIM 首帧使用混合和限速，不再因目标差大而 STOP；旧 `policy.max_initial_delta`
仅兼容读取。站立到位和摇杆回中要求继续保留。

必要的 STOP 条件继续保留：操作员急停，电机/IMU 失联或数据过期，非法数值，
标定参考不明确、起身到位超时、温度超限，驱动器故障及控制循环超时。
限幅不是动力学规划器；持续限幅会改变策略行为，也可能持续顶住限位，不能据此
认定上台阶问题已经解决。主机检查不等同于驱动器固件的电流/力矩限制，串口断线时
也无法保证 STOP 到达。

跟踪误差改为持续告警：

```ini
safety.max_tracking_error = 0.6
safety.tracking_warn_seconds = 0.2
```

默认每个关节误差连续超过 0.6 rad 达 0.2 s，才打印一次 `tracking_warning`；
恢复后打印 `tracking_recovered`。误差以“上一帧实际发送目标减当前反馈”计算，
不是限幅前模型请求。阻尼状态没有位置跟踪要求。旧 `safety.tracking_error_enabled`
键兼容读取但不再启用 STOP，即使配置为 `true` 也只提示该键已废弃。
启动打印 `tracking_error=warning_only`。告警不会增加电机跟踪能力，也不会改变 PD。

XZ2 当前保护阈值集中在 `configs/xz2_him.conf` 和控制循环中：启动等待 5 s；电机反馈
最大年龄 60 ms、IMU 最大年龄 50 ms；roll、pitch 各自阈值为 1.0472 rad（60°），
分别在最近 10 个 50 Hz 样本中有 5 个超限才告警，两个轴的次数不会相加；控制循环周期为
20 ms，单次计算/推理超过周期或
周期空档超过 60 ms 会停止，连续 3 次错过调度截止时间也会停止；电机驱动通信响应
超时为 5 ms，目标命令 100 ms 未刷新由硬件线程停止该腿电机；关节速度 15 rad/s（告警和输入限幅）；
目标变化速度 10 rad/s（限速执行）；跟踪误差连续超过 0.6 rad 达 0.2 s 告警；
XML 关节限位外反馈告警额外容差 0.05 rad；估算 PD 力矩和电机反馈力矩绝对值
超过 31.7 N·m 时只告警，不 STOP、不缩减 PD。`safety.max_torque_nm` 不再是停机阈值，
也不是驱动器内部力矩限幅。前馈力矩字段不能限制内部 PD 总输出；原始反馈不能被
截断来改变真实力矩。驱动器温度上限 70°C，绕组温度上限 90°C。
此外，启动站立要求各关节速度不超过 0.1 rad/s，正在运动时忽略本次请求，静止后
重新按 X；角度超限时初始目标投到 XML 边界，捕获的趴下目标也限幅。站立后要求
持续 1 s 满足位置误差 0.05 rad、速度 0.1 rad/s，最多等待 15 s。
输入命令限幅默认 `vx/vy/yaw_rate = ±1`（m/s、m/s、rad/s），
输入变化率分别为 0.5 m/s²、0.5 m/s²、0.5 rad/s²；站立/接管时各摇杆命令绝对值必须
小于 0.02。IMU 四元数范数必须在 0.9–1.1 内。电机故障/警告位、驱动器超时标志、非
有限反馈值也会立即触发停止。倾斜采用滚动窗口计数，只触发告警。
软件检查失败时会尝试发送 STOP；这不替代驱动器自身保护，
也无法保证串口断线时 STOP 能到达电机。

CSV 默认写到 `output/xz2_control.csv`，每次运行覆盖旧文件。记录关节反馈、目标、
动作、IMU/输入状态和循环耗时。每个 ID 另有 `requested_targetN`（模型动作转换后、
限幅/混合/限速前的请求）、`range_limitedN`、`slew_limitedN`；标记为 1 代表本帧
发生限幅或限速，`targetN` 才是最终控制目标。非策略阶段 `requested_targetN` 是
站立流程请求。终端每秒显示当前帧限制的位掩码，bit N 对应 ID N；CSV 每帧记录，
可用于检查间歇性或持续性限制。`--diagnose` 仍显示限幅前的策略请求和 `OUT_OF_RANGE`，
用于排查模型行为，不代表 `--run` 会将该越界请求发送给电机。
`--dry-run` 只对影子目标限幅并记录，不模拟使能电机的目标限速和闭环响应。
新增 `roll_rad`、`pitch_rad` 及逐 ID 的 `tracking_errorN`、`tracking_secondsN`、
`tracking_warningN`，便于区分短暂滞后和持续跟踪不足；另记录 `roll_warning`、
`pitch_warning`、`joint_angle_warningN`、`joint_speed_warningN`、`stand_blocked`。
后台日志线程只在告警出现和恢复时打印，避免持续刷屏。
力矩诊断追加 `estimated_pd_torqueN`、`estimated_torque_warningN`、`feedback_torque_warningN`。
`torqueN` 保留原始反馈，`kpN/kdN` 保留实际下发值；力矩超限不会更改增益或目标。
普通 Linux 是软实时系统，必须在部署小电脑上实测
四路串口 50 Hz、周期抖动和整机承重行为。

### 迁移退出和保护更新

将 `Sim2Real-xz2-torque-warning-update.tar.gz` 复制到小电脑的 `~/桌面/Sim2Real/`。
更新包只包含源码、测试和本说明，不包含模型、标定或配置文件。在小电脑执行：

```bash
cd ~/桌面/Sim2Real
tar -xzf Sim2Real-xz2-torque-warning-update.tar.gz
cmake -S deployment -B deployment/build
cmake --build deployment/build -j2
ctest --test-dir deployment/build -R 'him_deployment_runtime_test|him_exit_safety_test|xz2_him_hardware_loop_test|sim2real_hardware_test' --output-on-failure
./deployment/build/xz2_him_deploy --check
./deployment/build/xz2_him_deploy --dry-run --seconds 15
```

不要覆盖小电脑已经调好的串口、手柄、站立及 PD 配置。旧 `safety.max_tilt_rad`
会作为 roll/pitch 阈值的兼容默认值，新增轴阈值可分别覆盖它；旧跟踪 STOP 开关
不再生效。新按键和参数的补充方法见 [操作与保护](docs/operation_and_safety.md)。
启动应显示 `tracking_error=warning_only`、`attitude=warning_only joint_feedback=warning_only`、
两个姿态阈值、实机 PD 及阻尼 Kd。A=304、RB=311 已由当前手柄实测确认。
力矩更新还显示 `estimated_pd_torque=warning_only feedback_torque=warning_only`
和 `torque_gain_reduction=none`，表示本版本没有力矩超限停机或增益缩减。
核对只读测试后，再按前面的受支撑实机测试流程运行 `--run`。

## 搬到部署电脑

复制整个 `Sim2Real/`（包含 `deployment/models/xz2_him.onnx`、SDK 和标定 TXT），
在目标电脑重新执行上方 CMake 命令。不要复制旧 `build/` 目录；它包含生成时电脑的
绝对路径。

如果目标电脑已经有部署目录，当前精简保护版本使用上一节的更新包。
若只迁移此前的角度分支校正功能，则需要下面三个文件，并保留目标电脑的
配置、标定、模型和硬件路径：

```text
deployment/include/deployment/calibration.hpp
deployment/src/config/calibration.cpp
deployment/src/io/robot_io.cpp
```

然后在目标电脑的 `Sim2Real/` 目录重新编译并跑静态检查：

```bash
cmake --build deployment/build -j2
./deployment/build/xz2_him_deploy --check
```

接好电机后先运行只读诊断：

```bash
./deployment/build/xz2_him_deploy --diagnose
```

启动日志应为每个 ID 打印 `angle_branch`。重点确认 `q_rad` 与当前机械姿态和 XML 限位相符，
诊断最后显示所有反馈及目标均为 `OK` 后，再按部署流程进行受支撑的起身测试。若出现
`no 2pi-equivalent...` 或 `multiple 2pi-equivalent...`，不要按 X 起身；先检查该 ID 的标定、
映射和当前姿态。`--diagnose` 不会给电机发送位置目标。
