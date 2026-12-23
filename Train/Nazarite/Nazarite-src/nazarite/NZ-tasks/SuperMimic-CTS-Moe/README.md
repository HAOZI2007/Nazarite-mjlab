# XZ2 SuperMimic-CTS-Moe

现有 XZ2 盲走策略的 CTS 训练变体。地形、奖励、配置、网络、回放和训练循环均由本目录维护。两套任务仍使用共用的 XZ2 机器人资产和 mjlab 仿真。修改原 SuperMimic-Moe 的任务配置不会改变 CTS 默认值。

## 网络与训练

1. **并行采集。** 默认按地形分层固定分出约 75% 教师环境和 25% 学生环境。教师 MLP 读仿真特权状态与局部高度扫描，学生 MoE 读 5 帧 × 45 维本体历史。两侧各自生成 32 维 latent，拼接同一 MoE 速度估计和当前本体帧，使用共享的 12 维动作头。回放通过固定的环境编号区分角色。
2. **拟合世界模型。** 两组在 MuJoCo 中执行的动作和对应物理转移进入同一个回放。两组共同拟合一个世界模型。
3. **想象更新。** 从两组各采样起点。教师重新从每步预测状态查询地形，学生使用预测本体帧更新历史。两组回报按组平均后等权合并，用 BPTT 更新教师编码器和共享动作头，critic 额外输入角色标记。这一步冻结学生编码器参数，保留想象状态到动作的梯度。
4. **学生更新。** 在学生实际访问的仿真状态上查询教师，用教师 latent 的 MSE、同时刻本体速度 MSE 和 MoE 负载均衡训练学生编码器。学生有独立 Adam 和检查点状态。

CTS 分组、并行采集、共享动作头和学生蒸馏参考本地 `go2_rl_lab-lab3.0/source/rsl_rl/rsl_rl/moe_cts/`。本任务用 SuperMimic 想象目标来更新动作头。学生部署只依赖历史观测，保持原 225 维输入和 12 维动作协议。默认 8 个本体专家。当前版本没有深度分支、地形专家或 PROOF。

## 启动训练

在 `Train/Nazarite` 目录下运行。平地使用任务 ID 末尾的 `Flat`，粗糙地形使用 `Rough`。

```bash
uv run --no-sync python Nazarite-src/scripts/train_xz2_supermimic_cts.py \
  Nazarite-XZ2-SuperMimic-CTS-Moe-Flat --device cuda:0
```

用 `--task-config` 传入局部 JSON 可覆盖 `algo.teacher_env_ratio`、`algo.teacher_hidden`、`algo.student_learning_rate`、`algo.student_balance_coef` 等字段。默认三项标量分别为 `0.75`、`0.001` 和 `0.01`。两组都至少需要一个环境。

- `--init-student /path/to/blind/model.pt` 只导入兼容的盲走学生、归一化统计和共享动作头。教师、世界模型、critic 和优化器从头初始化。建议使用相同的 XZ2 观测布局、动作缩放和关节顺序。
- `--resume /path/to/cts/model.pt --continue-run True` 接续 CTS 轮次和优化器状态，`--max-iterations` 指定总轮数。续训时重建仿真与回放。检查点格式是 `supermimic_cts_moe_velocity_v1`。
- TensorBoard 的 `cts/` 记录两组仿真奖励、跌倒率、想象回报、蒸馏误差和各专家用量。每组控制损失按各自样本先求均值，因此环境比例不会直接变成两组控制目标的权重。
- 第一版关闭 CUDA Graph 捕获，仍可分别启用 CUDA BF16 和 PyTorch 编译。CPU 调试可传入 `--wm-compile False --fused-adam False`，并通过 JSON 缩小批量、网络和想象时域。

## 播放

```bash
uv run --no-sync python Nazarite-src/scripts/play_xz2_supermimic_cts.py \
  Nazarite-XZ2-SuperMimic-CTS-Moe-Flat --checkpoint /path/to/cts/model.pt
```

`xz2.rl.deployment.export_checkpoint()` 可以导出只包含学生路径的 TorchScript 和 ONNX。部署侧仍需使用对应运行的关节布局与动作缩放配置。
