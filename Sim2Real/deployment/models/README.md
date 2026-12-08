部署目录使用的模型文件为 `xz2_him.onnx`，对应 XZ2-HIM 训练记录
`Train/Nazarite/logs/rsl_rl/xz2_him_complex/2026-12-03_09-18-08/policy.onnx`。

SHA-256：`c8d942fb8ed9b748a5f4c196c829d183ee3c03139556154c9334a5b0e1d644fc`。

该模型输入为 282 维历史观测，输出 12 个关节动作。运行入口会检查导出元数据中的
关节顺序、观测顺序、动作尺度、默认关节角和 PD 增益。更换模型时，应同时核对对应
训练配置中的 `deployment/include/deployment/xz2_profile.hpp` 参数。
