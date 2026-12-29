<!-- Copyright (c) 2026-2027 zh -->

# SuperMimic 与 PROOF 教师来源

本目录由本项目维护，不依赖参考仓库的运行环境。当前任务采用PROOF官方教师网络与SuperMimic可微世界模型，任务特定观测、奖励、终止及地形规则留在`src/tasks/locomotion/go2_supermimic/`。配置与运行方式见 [算法与任务说明](../README.md)。

| 来源 | 固定版本与位置 | 采用内容及差异 |
|---|---|---|
| PROOF官方教师 | [proof-loco@ae910b8](https://github.com/syw-robotics/proof-loco/tree/ae910b821d635f04226489df80bdd77d1d7b0b82)，`source/z_rl_proof/proof_rl/models/proof_masked_teacher_model.py`、教师`z_rl_proof_ppo_cfg.py` | 本体与高程32维双编码、LayerNorm／ELU、高程tanh与回合mask、归一化当前帧直连、速度MSE；不迁入PPO、深度学生、不确定性估计或蒸馏 |
| 作者Z_RL依赖 | [z_rl@4c8f0a2](https://github.com/syw-robotics/z_rl/tree/4c8f0a2d1b7e7366d34edcdac5d060c53613451c)，`models/variants/group_mlp_encoder_model.py`、`modules/{mlp,normalization}.py`与`algorithms/ppo.py` | 隐藏层LN位置、累计总体方差/std+0.01、零初始计数，以及仅actor/critic主干的正交初始化；PROOF未锁依赖，本项目记录实际核对版本，不直接加载作者权重 |
| SuperMimic参考实现 | [go2-supermimic@d9eee9b](https://github.com/Zhengtianjin/go2-supermimic/tree/d9eee9b3f248e5300e636c433255db2c1c3e086a)，`supermimic/{train,world_model,buffer,imagine}.py` | 保留自回归物理监督、短时域BPTT、末端价值和lambda-return、真实回放；本项目改用纯均匀FIFO并删除优先采样及归档；网络和任务奖励改为当前教师 |
| 残差动力学与FK | [BlinkMimic@d264658](https://github.com/fuyichen0725/blinkmimic/tree/d264658d6c9ce61fb52f9f0f8985a369f3ccc409)，`train.py`、`networks.py`与`kinematics.py` | 既有残差／物理增量双统计、核心误差下限、零初始化世界模型输出、四元数积分及按本项目资产定义的FK；当前继续使用 |
| Muon＋Adam | [PartyMimic@69c53621](https://github.com/Roboparty/PartyMimic/tree/69c53621e6394f3c5dd7a923d0a93dcfcd1fb8eb)，`optim.py` | 保留当前矩阵分组、设备学习率、捕获方式；非有限值按原生优化器传播；actor所有Linear权重用Muon，偏置与LayerNorm参数用Adam，WM仅中间Linear用Muon，critic用Adam |
| CUDA Graph及编译 | 项目既有`cuda_graph.py`、`compilation.py`，工程来源[BlinkMimic](https://github.com/fuyichen0725/blinkmimic/tree/d264658d6c9ce61fb52f9f0f8985a369f3ccc409)与[InstantTrack@b9512a9](https://github.com/Huy-Quang-Dao/instantTrack/tree/b9512a96d4e82e6ddea9a6de3b03276888bbcb2c) | 保留更新图、设备采样、整体监督／critic／返回编译、BF16、微批及frames回放；捕获或编译异常直接暴露，不静默降级 |

`policy.py`仅保留`ProofTeacherActor`，不保留旧MoE路径。外部历史是逐帧旧到新，内部显式重排为作者逐观测项历史；高程只提供当前162点。`encode`的前三维速度由真实回放同一时刻标签监督，梯度与想象目标共同更新本体编码器；不使用想象速度作为监督标签。路线A通过任务提供的通用镜像描述符作2B动作与速度群投影，成对更新本体归一化统计；Go2排列、观测切分和高程尺寸定义均留在任务mdp，不硬编码到算法。

当前Go2世界模型输入411维（包含四足净空与77维仿真上下文），三个隐藏层使用Linear／LayerNorm／SiLU，输出102维；其中原97维学习物理转移，新增5维学习任意足绊脚与四条小腿接触事件，不学习总奖励头。监督与想象均在当前预测位姿查询地形及足净空，不再读取记录位姿的FP16地图。actor想象保留地形导数；critic沿用原有地形起伏停止梯度、机身高度保留导数的约定。这些是本项目SuperMimic适配，并非PROOF PPO中的原有机制。

真实接触由MjLab子步传感器记录；想象使用监督接触概率及已有最大持续耦合计时，last-air/last-contact及落地概率用于作者奖励。任意足绊脚和四条小腿接触在真实端按官方阈值生成标签，新增logit采用未加类别权重的BCE监督，想象奖励读取其概率，不再阈值判定回归接触力。这是可微近似，不宣称是接触事件的无偏期望。新模型与部署格式分别为`supermimic_proof_teacher_v4`与`supermimic_proof_teacher_policy_v1`，加载严格校验，旧v3/v2教师与MoE格式不兼容。

本项目另设独立FP32终止事件头（411→256→128→1），以包含终态的一步均匀回放监督机身接触logit，独立Adam与世界模型同步调度；想象保留输入导数并与任务失败合并。逐样本动作梯度裁剪只挂在想象路径，地板按完整想象批量缩放。上述属于本项目Parkour实验后的工程选择，路线A统一Flat/Rough/Parkour的411维输入以支持严格热启动；Round3既有实验与本次主线短时工程验收分开记录，不以接口验证代替行为达标。

PROOF及Z_RL原始BSD许可分别保留在 [LICENSE_proof](LICENSE_proof) 与 [LICENSE_z_rl](LICENSE_z_rl)。原世界模型／优化器的MIT许可继续保留如下。

以下保留所派生代码的MIT版权与许可原文：

```text
MIT License

Copyright (c) 2026 PartyMimic authors
Copyright (c) 2026 Fuyi Chen (BlinkMimic, from which this software is derived)
Copyright (c) 2026 Huy-Quang-Dao (InstantTrack, from which BlinkMimic is derived)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
