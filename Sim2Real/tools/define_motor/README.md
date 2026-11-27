# XZ1 电机角度标定网页

这个工具只读取 IM6014 反馈并发送 STOP 帧，不发送位置或速度目标。网页显示 12 个全局
电机 ID（0–11），每一路 RS-485 对应一条腿、三个连续 ID：

```text
通道 1: FL -> ID 0, 1, 2
通道 2: FR -> ID 3, 4, 5
通道 3: RR -> ID 6, 7, 8
通道 4: RL -> ID 9, 10, 11
```

在 `Sim2Real` 目录编译：

```bash
cmake --build xz1/build -j2
```

连接四路 USB-RS485 后启动。设备顺序按 `FL、FR、RR、RL`：

```bash
./xz1/build/xz1_motor_calibrator \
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
当前 `xz1.xml` 的髋关节轴是局部 `+X`，大腿和小腿关节轴是局部 `+Y`，需按各关节
坐标系判断。也可在仿真里把目标关节角略微增大，观察实物应朝哪个方向转动。
一次静态角度配对只能确定偏置，不能同时确定方向；先测方向再配对角度。
页面不会主动驱动电机旋转，“固定”只锁存读数，不锁住电机。

填入每个电机当前姿态对应的 XML 关节角，留空表示 `null`。点击“生成偏置 TXT”后，
浏览器下载文件，服务器的 `--output-dir` 也会保存同一份文件。
填写了 XML 角度的每个 ID 都必须明确选择方向并按“固定”，表格会显示锁存角和预览偏置；未冻结时
显示“先固定”，生成请求也会被拒绝。按“解除”后该 ID 恢复实时反馈，必须重新固定后才
能生成它的偏置。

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

每一行额外标注 `source`：该 ID 冻结时为 `frozen`，否则为生成瞬间的最新 `live` 反馈。
填写了 XML 角度的 ID 必须先冻结，否则拒绝生成文件，防止用变化中的实时反馈误算偏置。
空白 XML 角度对应的偏置输出为 `null`；未冻结的电机仍要求反馈新鲜且无警告/故障。

`sign` 未选择时输出为 `null`，填写了 XML 角度却未选择方向时拒绝生成文件。
部署程序需按文件中的 `sign` 和加法偏置公式接入换算；本工具只导出标定记录，
不会自动写入部署配置或修改编码器零点。

不接电机时可以先检查页面和下载流程：

```bash
./xz1/build/xz1_motor_calibrator --mock --port 8080 \
  --output-dir tools/define_motor/output
```

## 代码结构

- `calibration_service.*`：复用 `xz1/motor_control` 的四路异步读取，统一保存反馈并计算偏置。
- `http_server.*`：本地 HTTP 路由、静态文件、状态接口和 TXT 下载接口。
- `web/`：纯 HTML/CSS/JavaScript 页面，不依赖前端构建工具。
- `main.cpp`：命令行参数、串口拓扑和进程生命周期。

生成接口为 `POST /api/generate`，表单字段为 `unit=rad|deg`、`xml_0`…`xml_11`、
`sign_0`…`sign_11`。`sign` 仅接受 `1`、`+1`、`-1` 或空/`null`；与角度单位无关。
计算和校验由 C++ 后端执行，页面偏置仅为预览。

网页仅绑定 `127.0.0.1`，不会暴露到局域网。按 `Ctrl+C` 退出时，底层电机系统会发送
STOP 帧。
