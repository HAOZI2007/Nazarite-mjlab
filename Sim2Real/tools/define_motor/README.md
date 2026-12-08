# 四足机器人电机角度标定网页

这个工具只读取 IM6014 反馈并发送 STOP 帧，不发送位置或速度目标。网页显示 12 个全局
电机 ID（0–11），但允许任意数量的电机在线；单个 ID 无反馈不会停止其他电机的读取。
每一路 RS-485 对应一条腿、三个连续 ID：

```text
通道 1: FL -> ID 0, 1, 2
通道 2: FR -> ID 3, 4, 5
通道 3: RR -> ID 6, 7, 8
通道 4: RL -> ID 9, 10, 11
```

在 `Sim2Real` 目录编译：

```bash
cmake --build hardware/build -j2
```

连接四路 USB-RS485 后启动。设备顺序按 `FL、FR、RR、RL`：

```bash
./hardware/build/motor_calibrator \
  --output-dir tools/define_motor/output \
  /dev/ttyUSB0 /dev/ttyUSB1 /dev/ttyUSB2 /dev/ttyUSB3
```

浏览器打开 <http://127.0.0.1:8080>。如果设备路径不是 `ttyUSB0` 到 `ttyUSB3`，替换成
实际路径；波特率默认 6 Mbps，也可以显式写 `--baud 4000000`。

页面内部始终把输入保存为弧度。`rad/deg` 按钮只切换显示和填写单位，不改变电机反馈。
每个 ID 的“固定”按钮会在后端锁存该时刻的反馈角度；再按“解除”恢复实时反馈。
冻结值会保持到明确解冻或程序重启，页面轮询、输入其他关节角都不会覆盖它。
网页为每个 ID 提供“电机方向”：`待标定 / +1 同向 / -1 反向`，默认待标定，不假设
左右腿或相邻关节的电机安装方向相同。方向选择方法：

1. 先解除该电机的角度固定，观察实时反馈。
2. 手动沿 **XML 关节角增大** 的方向小幅转动关节，记下转动前后反馈角的变化。
3. 反馈角增大选择 `+1 同向`；反馈角减小选择 `-1 反向`。变化过小看不清时重新测量。
4. 将关节摆到已知 XML 角度的姿态，填写 XML 角度，按“固定”锁存对应反馈值。

XML 正方向由关节 `axis` 按右手定则确定，不能仅说顺时针/逆时针而不说明观察方向。
本项目 XZ2 模型的髋关节轴是局部 `+X`，大腿和小腿关节轴是局部 `+Y`，
请以当前部署使用的 XML/MJCF 为准，并按各关节坐标系判断。也可在仿真里把目标关节角略微增大，观察实物应朝哪个方向转动。
一次静态角度配对只能确定偏置，不能同时确定方向；先测方向再配对角度。
页面不会主动驱动电机旋转，“固定”只锁存读数，不锁住电机。

填入每个电机当前姿态对应的 XML 关节角，留空表示 `null`。点击“生成偏置 TXT”后，
浏览器下载文件，服务器的 `--output-dir` 也会保存同一份文件。
至少填写一个 XML 角度即可生成部分标定文件。每个填写了 XML 角度的 ID 都必须在线、
反馈新鲜且无故障，明确选择方向并按“固定”；未冻结时显示“先固定”，生成请求会被拒绝。
未填写 XML 角度的 ID（包括离线电机）整行输出 `null`，不影响已标定电机导出。
按“解除”后该 ID 恢复实时反馈，必须重新固定才能为该 ID 生成偏置。

偏置定义写在文件头部：

```text
xml_angle_rad = sign * feedback_angle_rad + offset_rad
offset_rad = xml_angle_rad - sign * frozen_feedback_angle_rad
feedback_target_rad = sign * (xml_target_rad - offset_rad)
xml_velocity_rad_s = sign * feedback_velocity_rad_s
```

例如冻结反馈为 `0.5 rad`，已知 XML 角度为 `0.2 rad`，方向为 `-1`，则偏置为
`0.2 - (-1 × 0.5) = 0.7 rad`。后续反馈 `0.6 rad` 对应 XML 角度 `0.1 rad`。
角度和速度均为减速器输出轴数值，不能再次乘除减速比。
方向改动会重新计算偏置，但保持原始冻结反馈角不变；rad/deg 切换不改变方向。
方向和 XML 输入保存在当前页面中，刷新页面后需要重新填写，已导出的 TXT 不受影响。

TXT 格式版本为 `2`，列顺序如下（相较旧格式新增 `sign` 列）：

```text
id sign feedback_angle_rad xml_angle_rad offset_rad feedback_angle_deg xml_angle_deg offset_deg source
```

每一行额外标注 `source`：已标定 ID 为 `frozen`，未标定 ID 整行的各列均为 `null`。
偏置只根据冻结角计算，避免用变化中的实时反馈误算。

`sign` 未选择时输出为 `null`，填写了 XML 角度却未选择方向时拒绝生成文件。
部分标定文件用于分阶段保存记录；部署程序仍要求 ID 0–11 全部有方向、XML 角和冻结反馈，
因此含有 `null` 的部分文件不能直接用于实机部署。完成全部关节后再导出完整文件。
本工具不会自动写入部署配置或修改编码器零点。

不接电机时可以先检查页面和下载流程：

```bash
./hardware/build/motor_calibrator --mock --port 8080 \
  --output-dir tools/define_motor/output
```

## 代码结构

- `calibration_service.*`：四路独立轮询；单个电机超时只影响该 ID，并保存冻结角与偏置。
- `http_server.*`：本地 HTTP 路由、静态文件、状态接口和 TXT 下载接口。
- `web/`：纯 HTML/CSS/JavaScript 页面，不依赖前端构建工具。
- `main.cpp`：命令行参数、串口拓扑和进程生命周期。

生成接口为 `POST /api/generate`，表单字段为 `unit=rad|deg`、`xml_0`…`xml_11`、
`sign_0`…`sign_11`。`sign` 仅接受 `1`、`+1`、`-1` 或空/`null`；与角度单位无关。
计算和校验由 C++ 后端执行，页面偏置仅为预览。

网页仅绑定 `127.0.0.1`，不会暴露到局域网。按 `Ctrl+C` 退出时，读取线程停止，底层
不会发送运动目标。
