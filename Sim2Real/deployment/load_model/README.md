这里存放部署使用的 ONNX 模型，默认文件名为 `xz1_him.onnx`。

当前沿用此前空推理配置的模型：
`Train/Nazarite/logs/rsl_rl/xz1_him_complex/2026-10-25_22-04-31/policy.onnx`。
SHA-256：`ed7e1927507bcef81bd509a4896c198a15df4a902efa11da4718c674b07ed4d0`。
对应观测为 `47 × 6 = 282` 维，输出 12 维，关节顺序为 FL、FR、RR、RL，
每条腿为髋、大腿、小腿。模型文件被仓库 `.gitignore` 忽略，复制到小电脑时需单独带上。

启动会检查模型维度及训练元数据。动作偏置、关节限制、控制周期和步态周期仍来自
`xz1/him/deployment_config.hpp`；当前导出文件未完整记录这些参数。
更换模型时必须核对其训练配置，不能仅凭输入输出维度相同就认定兼容。
