# XZ1-HIM 50 Hz 实机部署

这里是 C++ 控制入口，复用 `../xz1/` 的电机、IMU、手柄和 HIM 模块。
主线程按 20 ms 调度，IMU 和四路 RS-485 各自后台采集，独立线程写日志。
普通 Linux 下属于软实时，实际周期和延迟需要在目标小电脑上测量。

## 1. 目录与架构

```text
deployment/
├── CMakeLists.txt
├── load_model/                 ONNX 模型，默认 xz1_him.onnx
├── calibration/                网页导出的电机方向/偏置 TXT
├── configs/xz1_him.conf         设备、启动、控制和保护参数
├── include/deployment/         公共数据类型和模块接口
├── src/
│   ├── main.cpp                命令行与 50 Hz 调度
│   ├── config/                 配置解析、标定读取、坐标换算
│   ├── control/                启动状态机、观测/推理、目标检查
│   ├── io/                     硬件后台接口、模拟硬件、操作输入
│   └── runtime/                异步 CSV 日志
├── tests/                      控制逻辑与四路串口仿真测试
└── output/                     运行生成的 control.csv
```

模型、标定和硬件配置分开放置。配置中的相对路径以**配置文件所在目录**为基准，
与终端工作目录无关；`--model` 命令行覆盖路径以终端工作目录为基准。

## 2. 编译和测试

下面所有命令在 `Sim2Real` 目录执行，不需要 Conda：

```bash
cd /home/haozi/桌面/Nazarite-mjlab/Sim2Real
cmake -S deployment -B deployment/build -DCMAKE_BUILD_TYPE=Release \
  -DONNXRUNTIME_ROOT="$PWD/sdk/onnxruntime-linux-x64-1.31.1"
cmake --build deployment/build -j2
ctest --test-dir deployment/build --output-on-failure
./deployment/build/xz1_him_deploy --help
```

需要 Linux、CMake ≥ 3.16、C++17 编译器和 ONNX Runtime C++ SDK。
原来的 `cmake --build xz1/build -j2` 也会构建本程序，输出 `xz1/build/xz1_him_deploy`。
任选一种；本文统一使用 `deployment/build`。换电脑时复制源码、模型和 SDK，
在新电脑重新编译，不复制 `build`。没有 SDK 时仅构建基础模块和测试，不构建部署入口。

## 3. 模拟联调

```bash
./deployment/build/xz1_him_deploy --mock --auto-start --seconds 12
```

使用真实 ONNX 推理，机器人状态由简单位置跟随器产生，不打开硬件。
自动走完增益渐增、站立轨迹、到位保持和策略接管。退出时报告实际频率、最大工作耗时、
推理 P95 和超时次数。此模式无需标定文件，单位映射仅在内存中用于模拟。
模拟器没有机身动力学、接触和重力负载，只验证数据链路，不能预测实机稳定性。
模拟的到位参考采用 `stand.target`，因为没有承重偏移。
新模型在模拟中触发保护时，应检查模型和输入，不能为了通过模拟随意放宽实机限制。

## 4. 真实硬件配置

编辑 `deployment/configs/xz1_him.conf`，修改后重启程序即可，无需重新编译。

| 参数 | 含义 |
| --- | --- |
| `model` | 默认 `../load_model/xz1_him.onnx` |
| `calibration` | 网页导出的真实标定 TXT |
| `motor.port0`…`port3` | FL、FR、RR、RL 四路串口 |
| `motor.baud` | 默认 6000000，也支持 4000000 |
| `motor.response_timeout_ms` | 单电机响应超时，默认 5 ms，允许 1～20 ms |
| `imu.device` | IMU 串口，按实际修改 |
| `imu.gyro_scale` | 原始陀螺单位转 rad/s，默认按 deg/s 转换 |
| `imu.sensor_to_body_wxyz` | 从传感器坐标到机身坐标的单位四元数 |
| `imu.quaternion_inverse` | 设备发 world→sensor 时 true，否则 false |
| `gamepad.device` | `/dev/input/eventX`，或 `none` 使用键盘 |
| `command.max` | 按 `vx,vy,yaw_rate` 排列，默认 `1,1,1`；前两项单位 m/s，第三项 rad/s，每项可设为 0～1 |
| `command.slew` | 指令每秒最大变化量，平移为 m/s²，转向为 rad/s² |

默认手柄命令范围为 `vx ∈ [-1,1] m/s`、`vy ∈ [-1,1] m/s`、
`yaw_rate ∈ [-1,1] rad/s`。第三项表示绕机身 Z 轴的转向角速度。
摇杆先经过死区和归一化，再乘 `command.max` 中对应的上限；例如设置为
`0.5,0.3,0.5` 时，范围为 ±0.5 m/s、±0.3 m/s、±0.5 rad/s。
限幅和渐变后的物理量直接传入 HIM 观测，不再归一化，也不转为度/秒。

ID 固定按 action 排列：FL=0/1/2、FR=3/4/5、RR=6/7/8、RL=9/10/11。
程序拒绝重复串口，包括不同符号链接指向同一设备的情况。
建议使用 `/dev/serial/by-id/` 稳定路径，避免插拔改变编号。
FTDI 的四路 `latency_timer` 都应检查为 1 ms；控制模式发现大于 1 ms 会拒绝启动，
程序不会自行 sudo 修改。设置方法见 `../README.md` 的 USB 延迟说明。

把网页生成的 TXT 复制为 `deployment/calibration/motor_offsets.txt`。
必须是版本 2、ID 0–11 齐全、方向 ±1、XML 角与偏置非空，来源均为 `frozen`。
有 null、重复 ID、单位不一致或公式不一致时拒绝加载。

```text
q_xml = sign × q_motor + offset
dq_xml = sign × dq_motor
q_motor_target = sign × (q_xml_target − offset)
```

角度/速度已经是减速器输出轴单位，不能再次乘除减速比。限位检查在 XML 坐标中进行，
不对多圈反馈取模。编码器参考变动后应重新确认标定。

IMU 数据需要转换为 X 向前、Y 向左、Z 向上，姿态为 body→world、wxyz，世界 Z 向上。
顶面中心安装位置适用于当前 HIM；朝向、四元数方向和陀螺单位需实测核对。
水平静止时投影重力应接近 `(0,0,-1)`。默认单位安装四元数仅适用于已经与机身轴
对齐的传感器；程序不会自动推断安装朝向。

## 5. 真实状态只读推理

先检查配置、模型和标定，不打开任何设备：

```bash
./deployment/build/xz1_him_deploy --check
```

再接入全部硬件，运行真实反馈推理：

```bash
./deployment/build/xz1_him_deploy --dry-run --seconds 30
```

读取关节、IMU 和手柄，构造历史观测并推理，在 CSV 中记录假想目标。
底层只发送 STOP/禁用帧，按 `1/2` 或手柄也不会使能电机。
STOP 释放保持力矩，机器人仍需支撑。设备、标定不完整、数据超时或预测越界都会退出。

## 6. 实机控制

```bash
./deployment/build/xz1_him_deploy --run
```

要求有交互终端或已配置手柄，启动后保持待机，不自动运动。
`--auto-start` 仅允许模拟模式。

| 键盘 | 手柄 Linux evdev 按键 | 功能 |
| --- | --- | --- |
| `1` | Start | 待机时开始站立流程 |
| `2` | A / BTN_SOUTH | 到 ready 后开始 HIM 接管 |
| 空格 / q / Esc | B / BTN_EAST 或 Back | STOP 并退出 |
| Ctrl+C | — | STOP 并退出 |

站立和接管时摇杆必须回中。Start 表示启动站立，不执行仿真 reset。
提前按 `2/A` 不预约接管，需要到 ready 后重新按。
手柄实体标签可能不同，应先核对 Linux 按键映射。摇杆沿用左 Y 前进、左 X 侧移、
右 X 转向，策略接管完成后才接受行走指令，并按 `command.slew` 渐变。
键盘模式的行走指令为零，可用于测试零指令站立策略。

```text
waiting → gain_ramp → standing → settling → ready → blending → policy
  禁用      保持当前角     同步轨迹     到位保持    等待操作    渐进接管    50 Hz推理
```

启动要求新鲜完整、基本静止且在 XML 范围内的关节反馈。第一条目标取实测角，先保持
并渐增增益，再从捕获姿态做 12 关节同步五次插值，取全部关节所需最长时间：

```text
s(u) = 10u³ − 15u⁴ + 6u⁵
q(t) = q_start + s(t/T) × (q_stand − q_start)
T ≥ max(T_min, 1.875×|Δq|/v_max, sqrt((10/√3)×|Δq|/a_max))
```

这不是从任意趴卧状态起身的规划器，关节插值不能保证足端无碰撞或机身不落地。
首次测试应托住/吊起机身，避免低增益接管时失去支撑；确认路径、方向后再测试承重。
程序没有接触检测、主动平衡起身或重力补偿控制器。

### 站立参数与承重到位判据

| 参数 | 默认及含义 |
| --- | --- |
| `stand.target` | `kActionOffset`，含训练静态负载补偿的发送目标 |
| `stand.expected_pose` | 每腿 `(0,0.83,-1.7404)`，用于到位判断的实际反馈姿态 |
| `stand.min_seconds` | 插值最短 3 s，不含增益渐增和保持 |
| `stand.max_speed` / `max_acceleration` | 0.5 rad/s、1 rad/s² |
| `stand.gain_seconds` / `initial_gain_scale` | 渐增 1.5 s，起始增益比例 0.1 |
| `motor.kp_scale` / `kd_scale` | 默认 1，只允许 `(0,1]` |
| `stand.position_tolerance` / `speed_tolerance` | 0.05 rad、0.1 rad/s |
| `stand.settle_seconds` / `settle_timeout` | 连续稳定 1 s，最多等待 15 s |
| `policy.blend_seconds` / `max_initial_delta` | 接管 1.5 s，首次目标差不超过 0.5 rad |

承重 PD 控制存在稳态误差，实际反馈和补偿后的发送目标不必相等。
应验证或调节 `stand.target`，使承重反馈接近 `stand.expected_pose`。
无负载/吊起测试通常应把 `stand.expected_pose` 设成 `stand.target`。
不要以放宽容差代替负载和站立目标验证。

训练增益为髋/大腿 Kp=32、Kd=1.9，小腿 Kp=35、Kd=1.8，均为输出轴单位，
高于之前三电机空载测试值，尚未完成整机承重验证。降低增益会改变动力学，可能导致
原站立补偿失效，不能视为必然更稳定。

ready 阶段记录真实历史观测；接管时站立目标逐渐混合到模型目标，行走指令保持零。
last_action 使用实际下发目标对应的 action，混合结束后等于模型裁剪后的 action。
不把电机原始角、标定偏置填入 last_action。历史是当前帧优先的 6×47 维，
相位只在接管/策略阶段按 0.02 s 前进。

## 7. 保护、退出和日志

| 配置项 `safety.*` | 默认阈值 |
| --- | --- |
| `startup_timeout` | 最多等待完整状态 5 s |
| `feedback_max_age_ms` | 反馈 60 ms，允许 20～100 |
| `imu_max_age_ms` | IMU 最旧分量 50 ms，允许 10～100 |
| `max_cycle_gap_ms` | 循环间隔 60 ms，允许 20～100 |
| `max_consecutive_overruns` | 连续调度超时 3 次，允许 1～10 |
| `max_tilt_rad` | 机身 Z 轴偏离世界竖直方向 0.8 rad |
| `max_joint_speed` / `max_target_speed` | 反馈 15 rad/s、目标变化 10 rad/s |
| `max_tracking_error` | 上轮目标与当前反馈差 0.6 rad |
| `joint_limit_slack` | 实测角限位宽容 0.05 rad，目标不放宽 |
| `max_torque_nm` | 实测/理想 PD 估算力矩 31.7 Nm |
| `max_driver_temp_c` / `max_winding_temp_c` | 70℃、90℃ |

当轮计算超过 20 ms 时，拒绝再提交旧状态算出的命令并停止。
故障/警告、IMU或手柄断连、状态过期、目标越界、跟踪异常和阈值超限都会退出并尽力
向四路发送 STOP。底层还有 100 ms 目标更新看门狗和电机 1 s 通信超时保护。
程序不会自动故障重启、回零、坐下或保持最后姿态。STOP 释放力矩；断电或通信断开时
不能保证 STOP 送达，硬件支撑和物理急停仍然必要。

力矩阈值是反馈/估算后的中止条件，**不是电机固件中的实时力矩饱和限制**，不能替代
驱动器电流保护。主机理想 PD 估算也不保证与实机瞬态力矩一致。

CSV 默认 `deployment/output/control.csv`，每次运行覆盖；保留历史时先更改 `log` 或另存。
每轮记录反馈角/速度、目标、action、增益、力矩、状态年龄、串口耗时和超时数。
终端约每秒打印一次。日志队列满或短暂争用时丢日志以免阻塞控制，退出统计 dropped_logs。
推理 P95 最多统计本次前 30000 个策略样本。

## 8. 模型兼容性与验证范围

默认模型沿用此前配置的 `2026-10-25_22-04-31/policy.onnx`，已复制到 load_model。
检查 float `[1,282]→[1,12]`、历史顺序、关节顺序、动作尺度、参考角与 PD 增益元数据。
ONNX 内部归一化保持原样。动作偏置、限位、控制/步态周期仍由
`../xz1/him/deployment_config.hpp` 定义；旧模型元数据未完整包含这些参数，更换模型时
必须核对配套训练配置，不能仅靠维度相同就认定兼容。

测试覆盖正反向标定、五次轨迹、启动/策略历史、异常状态、四路串口伪终端、只读模式
不使能，以及 IMU/一路电机丢失后的停止。串口测试使用恒定输出的小型 ONNX，
只验证软件接线与生命周期。真实模型也进行了模拟联调；这些均不代表实机运动验证。
仍需在小电脑和真实机器人上测试四路 50 Hz、机械路径、增益、负载和策略稳定性。
