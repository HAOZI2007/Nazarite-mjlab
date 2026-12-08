# XZ2 操作、实机 PD 与保护

在小电脑的 `~/桌面/Sim2Real/deployment/configs/xz2_him.conf` 修改参数，保存后重启程序
生效。更新源码后需要重新编译；只改配置无需编译。保留小电脑现有的配置、模型和标定。

## 操作与状态

| 操作 | 键盘 | 手柄 | 行为 |
| --- | --- | --- | --- |
| 起身 | 1 | X | 待机／阻尼 → 增益渐增 → 起身 → 到位检测 → Ready |
| HIM 接管 | 2 | Y | 仅在 Ready 后进入混合及策略控制 |
| 正常趴下 | 3 | A | 停止策略推理，平滑返回首次起身前的姿态，再进入阻尼 |
| 阻尼退出 | 4 | RB | 立即停止策略，Kp=0、速度目标=0、前馈力矩=0、Kd 保持配置值 |
| 独立急停 | 空格、q、Esc、Ctrl+C | B／Back | 尝试发送 STOP，释放电机保持力矩并退出程序 |

正常趴下前先让摇杆回中并停止行走。程序在本次进程第一次按 X 时记录真实关节姿态，
这个姿态应是适合趴下的姿态；记录时会限幅到 XML 范围，避免保存不可执行目标。
若从站立姿态启动，返回的也只是站立姿态。程序不推断
地面位置，也不规划足端避障。趴下参数为：

```ini
down.min_seconds = 3
down.max_speed = 1
down.max_acceleration = 1
damping.kd = 1.8
```

12 个关节使用同步五次轨迹，速度单位 rad/s、加速度 rad/s²，实际时长可能大于最短
时长。最后的目标命令到达记录姿态后进入阻尼；这不证明实际足端或机身已接触地面。
阻尼只阻碍运动，不提供位置支撑，机身会因重力下降，首次测试需要支撑。
阻尼过程中程序持续通信，失联、驱动器／温度故障和急停仍可停止。它不会自动恢复策略，
需要再次 X 起身、Ready 后 Y 接管。待机时 A/RB 不会使能电机，阻尼中 A 不启动趴下。
同时请求时优先级为：急停 > 阻尼 > 趴下 > 起身 > 策略。`--seconds` 到期仍直接 STOP，
不自动执行趴下；切勿把它当正常趴下计时器。

原 B／Back 急停不变。当前手柄已实测 A=304、RB=311。更换手柄时可用只读工具确认：

```bash
./hardware/build/gamepad_test --list
./hardware/build/gamepad_test /dev/input/eventX --buttons
```

把 eventX 换成实际设备。现有 X/Y/B 已实测为 307/308/305；下面两项若没有就添加，
已有同名键就修改，避免重复。六个功能的码值必须互不相同：

```ini
gamepad.button_down = 304
gamepad.button_damping = 311
```

若需更新只读手柄工具，在小电脑运行 `cmake --build hardware/build --target gamepad_test -j2`。

## 实机 PD 调整

起身、Ready、策略和正常趴下使用同一套实机增益；起身仍有原来的增益渐增。
模型训练基准保持髋／大腿 Kp=32、Kd=1.9，小腿 Kp=35、Kd=1.8，ONNX 元数据按这些
基准验证。不要为调实机而修改 `xz2_profile.hpp` 或 ONNX 元数据。

```ini
motor.kp = 32,32,35,32,32,35,32,32,35,32,32,35
motor.kd = 1.9,1.9,1.8,1.9,1.9,1.8,1.9,1.9,1.8,1.9,1.9,1.8
motor.kp_scale = 1
motor.kd_scale = 1
```

顺序为 ID0–11，即 FL、FR、RR、RL，每条腿髋、大腿、小腿。最终增益为每项数组值
乘对应全局倍率。旧配置没有数组时使用训练基准。倍率现在允许大于 1，启动前校验
最终值为正、有限且符合 IM6014 协议编码范围；协议范围不是推荐调参范围。

当前代码没有擅自提高默认增益。如果要小步尝试整体增加 P，可先保持数组原值，
把 `motor.kp_scale` 从 1 改为 1.1，`motor.kd_scale` 保持 1。这时髋／大腿 P=35.2、
小腿 P=38.5，D 仍是 1.9／1.8。若现有配置倍率已不是 1，先看启动打印的最终值，
不要叠加增幅。P 增加不要求 D 同比增加；D 过大也可能让抬腿乏力。出现振荡时再
结合跟踪和速度日志评估 D。先做受支撑和低速平地测试，再测台阶。

也可只调整某个关节，如数组第 9 项对应 ID8 的右后小腿。改变 PD 会改变实际站立
平衡及策略响应，到位判据可能需要重新核对；不能靠提高 PD 解决机械卡住。
估算 PD 力矩和反馈力矩仅用于告警；调大 P 后同样误差会产生更大的力矩需求。

## 姿态保护与持续跟踪告警

```ini
safety.max_roll_rad = 1.04719755
safety.max_pitch_rad = 1.04719755
safety.tilt_window_samples = 10
safety.tilt_trigger_samples = 5
safety.max_tracking_error = 0.6
safety.tracking_warn_seconds = 0.2
```

roll 是绕机身 X 轴横滚，pitch 是绕 Y 轴俯仰，由归一化的 body→world 四元数提取。
阈值先各保留 60°，支持范围为大于 0 且不超过 1.5 rad。两个轴分别统计窗口，任意
一个轴在最近 10 帧中至少 5 帧超过本轴阈值才告警，继续运行；不同轴的超限次数不相加。
可单独修改 pitch 适配坡面和台阶。它不再检查旧的合成倾角，纯 yaw 不触发告警。
真实四元数和重力投影不截断，否则会改变策略感知的机身方向。
旧 `safety.max_tilt_rad` 兼容为两个轴的默认阈值；明确写出的新轴阈值优先，
与各行书写顺序无关。

每个关节误差采用上一帧实际发送的目标减当前反馈。绝对值连续超过 0.6 rad 满
0.2 s 时告警一次，恢复后清零并记录恢复，再次持续超限才重新告警。不因此 STOP，
但驱动器故障、通信等独立故障仍可能停止。旧 `safety.tracking_error_enabled`
仅兼容读取，即使 true 也不再恢复瞬时误差 STOP。没有位置刚度的阻尼状态不检查
跟踪告警。

## 角度和速度的限幅与告警

策略位置目标始终限幅到 XML 上下限；目标每周期变化不超过
`min(safety.max_target_speed, safety.max_joint_speed) × 0.02`，两个参数单位均为 rad/s。
默认分别是 10 和 15，因此每周期最多变化 0.2 rad。起身、策略和正常趴下使用同一
最终目标限制。策略首帧不再因目标差大而 STOP，而是使用原有混合和限速；旧键
`policy.max_initial_delta` 仅兼容读取。速度目标为零的阻尼没有位置变化率要求。

实际反馈角度／速度超限只告警，原始值完整保留在 CSV 的 `qN`／`dqN`，不会被
伪装成限幅后的测量值。策略使用一份副本：关节角截断到 XML 范围，关节速度截断
到 `±safety.max_joint_speed`。`--run`、`--dry-run`、`--diagnose` 使用相同处理。
角度告警阈值为 XML 上下限向外加 `safety.joint_limit_slack`（默认 0.05 rad），
容差不扩大实际目标范围或策略输入范围。速度超过 15 rad/s 默认告警，不因速度本身 STOP。
截断输入和目标不能保证物理关节已经减速或回到范围内；力矩告警继续使用真实反馈。

起身时若关节仍在运动（默认任一关节速度大于 0.1 rad/s），本次 X 请求被忽略并记录
`stand_blocked`，程序保持当前待机／阻尼状态，不退出；静止后重新按 X。
反馈角超出范围时，起身初始目标投到最近边界，然后按轨迹执行，首个位置目标可能与
当前真实角度不同。若误差造成估算力矩超限，只告警，不因力矩数值本身 STOP。
上电分支校正找不到范围内的等价角时使用离范围最近的 2π 分支，保留真实超限值并
告警；多个等价候选或最近分支完全等距仍视为标定参考不明确，停止以避免选错圈数。

阻尼时 Kp=0、目标速度=0、前馈力矩=0，输出力矩近似 `-Kd × 实际关节速度`。
例如 Kd=1.8、实际速度=2 rad/s 时，阻尼力矩约为 -3.6 N·m：阻碍旋转但不拉回某个角度。

## 力矩告警与固定 PD

`safety.max_torque_nm = 31.7` 现在只表示告警阈值。每个周期在目标限幅、限速后计算
`estimated_pd_torque = Kp × (target - q_raw) - Kd × dq_raw`，绝对值超过阈值时记录
`estimated_torque_warning`。电机返回的真实力矩绝对值超过同一阈值时记录
`feedback_torque_warning`。两种超限均继续执行，不 STOP、不缩减 P/D，也不修改目标
来间接限制力矩。估算值与反馈值保持原样，便于看到超限幅度及恢复过程。

普通起身／Ready／策略／趴下仍使用同一套配置 PD；保留原先起身增益渐增和手动阻尼
的行为，力矩告警不会额外改变增益。阻尼状态的估算力矩超限也只告警，Kd 不变。

当前使用电机内部位置 PD，协议中的力矩字段是前馈力矩，不是总力矩上限。主机只
读取反馈，不能把已经发生的力矩“截断”；当前实现没有电机侧总力矩限幅功能，不能
保证实际力矩不超过该阈值。真实反馈超过标称上限仍会原样显示，不能假定不会发生。
若驱动器同时报告故障／警告位、超温，或反馈包含 NaN/Inf，仍按独立故障 STOP。

## 日志与代码位置

CSV 在原有列后新增 `roll_rad`、`pitch_rad`、`tracking_errorN`、`tracking_secondsN`、
`tracking_warningN`（N 为 ID）。`targetN` 是实际目标，`requested_targetN` 是限幅前
请求，`range_limitedN`、`slew_limitedN` 表示本帧被限制。告警打印与磁盘写入在后台
日志线程中完成，避免控制循环因频繁打印阻塞。
还记录 `roll_warning`、`pitch_warning`、`joint_angle_warningN`、`joint_speed_warningN`、
`stand_blocked`。超限出现及恢复时在后台打印一次，持续超限不会每周期刷屏。
每个 ID 还记录 `estimated_pd_torqueN`、`estimated_torque_warningN`、
`feedback_torque_warningN`；原 `torqueN` 始终是电机原始反馈，`kpN`／`kdN` 是实际
下发增益。后台线程打印 `estimated_torque_warning/recovered` 与
`feedback_torque_warning/recovered`，控制循环只做计算和入队。

| 职责 | 文件 |
| --- | --- |
| 参数和协议范围校验 | `src/config/config.cpp`、`include/deployment/config.hpp` |
| 起身、正常趴下、阻尼和策略状态 | `src/control/controller.cpp` |
| roll/pitch 窗口、反馈检查、跟踪告警 | `src/control/safety_monitor.cpp` |
| PD 力矩估算及告警标志，不修改增益 | `src/control/torque_monitor.cpp` |
| 键盘和手柄操作 | `src/io/operator_input.cpp`、`../hardware/remote_control/` |
| 日志与告警打印 | `src/runtime/telemetry.cpp` |

故障停止仍包括操作员急停、通信失联／过期、非法数据、标定参考不明确、
温度和驱动器故障、起身到位超时、控制循环超时。关节角度、关节速度、roll/pitch、
持续跟踪误差以及估算／反馈力矩超限本身均不触发 STOP。软件 STOP
不等同于物理断电；通信中断时无法保证命令到达。
