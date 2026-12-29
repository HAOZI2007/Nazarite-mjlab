<!-- Copyright (c) 2026-2027 zh -->

# Go2 PROOF 教师任务来源

当前教师以用户指定的 [proof-loco@ae910b821d635f04226489df80bdd77d1d7b0b82](https://github.com/syw-robotics/proof-loco/tree/ae910b821d635f04226489df80bdd77d1d7b0b82) 为基准，适配本项目Go2／MjLab／SuperMimic。论文结构与该后续重实现存在差异，当前采用代码的32+32+45 actor输入，不采用论文64+64结构。

| 本项目位置 | 上游实际位置 | 对齐内容及适配 |
|---|---|---|
| `mdp/reference_task.py`、`state_spec.py` | PROOF `go2_parkour/mdp_cfg/observations_cfg.py`、`config/vanilla_heightmap_parkour_env_cfg.py`，本项目main的任务记忆 | 10帧45维本体、当前162点高程、80维特权状态；Critic另追加43维main式奖励／命令记忆，总285；高程9×18按x内层展开，body到地面高度减0.25；保留作者逐项clip与本体噪声，高程无噪声；本项目关节顺序及足端site不变 |
| `rl/transition_adapter.py`、`mdp/reference_task.py` | `mdp_cfg/events_cfg.py`、`mdp/events.py` | 回合级高程mask，普通地形40%关闭；flat未在作者名单中，因此平地家族始终开启；当前随机格块映射discrete，台阶与斜坡映射对应普通地形 |
| `mdp/reference_rewards.py`与集中reward配置 | `mdp_cfg/rewards_cfg.py`、`mdp/rewards.py`及`use_pretrain_terrain(True)` | 20项基础奖励的真实计分对齐源码，实际权重以集中配置为准；绊脚与calf接触在真实端生成0/1标签、想象端用监督事件概率计算期望惩罚。预训练删除stuck、cheat、穿透；时长方差保留来源的地形屏蔽方向；按用户要求，两阶段均追加与feet_air_time相同的命令门控（平移指令模长>0.1m/s或偏航指令绝对值>0.1rad/s），零速及阈值内指令不计该项；所有奖励乘一次dt，50Hz失败项为-2/step |
| `body_orientation_l2`、`foot_slip`、`stand_still_joint_vel_l2` | 本项目`main@9c3a8ad5658dbef1acf4ff98997b64d01e45f90d`的`mdp/reference_rewards.py`及集中reward配置 | 按用户要求追加三项，权重均为−0.1，加路线A直行项后总计24项；倾斜项直接取步进后机身投影重力xy平方和，不归一化或裁剪。其余两项沿用平移命令模长加偏航绝对值的0.1阈值，滑移使用瞬时found与世界水平足速平方，站立使用关节速度平方和。保留PROOF原有feet_slide及其接触历史定义；复用现有状态与想象接触概率，不增加模型维度 |
| `stand_still` | 同上`main@9c3a8ad`的站立奖励 | 普通地形按用户要求采用关节偏差平方和、权重−2.0，平移命令模长加偏航绝对值≤0.1时启用；二阶段Parkour保留上游二范数、权重−1.0及原命令门控 |
| 接触与力矩辅助量 | 作者LocoLab [37e567d](https://github.com/syw-robotics/LocoLab/tree/37e567d81ec0198a8984b5c5650cd4489d3a56d3)，`velocity/mdp/{rewards,observations}.py` | 当前足净力先从MuJoCo对地反作用力转换为作用于机器人的世界力，再按正分量>1N后减0.5；滑移使用3物理步历史；非期望接触只计calf。当前资产足端属于calf，按每腿calf几何体净和并排除足几何。限幅前PD力矩从native仿射力模型与实际延迟ctrl恢复，施加力矩另外记录；软限额按实际actuator_ids读取MuJoCo执行器forcerange，纯张量任务从control.effort_limit初始化逐关节向量 |
| 事件概率监督 | 本项目SuperMimic适配，官方PPO没有对应预测头 | 物理视图147维＋四元数4维，模型输入411／输出102；新增任意足绊脚及四腿calf接触logit，以真实标签的未加权BCE均值监督，原97维物理回归MSE保留。真实与想象奖励统一读取事件字段；不把概率校准或能力改善视为已验证 |
| 默认站姿 | 本项目集中配置（上游参考PROOF `assets/unitree.py::UNITREE_GO2_D435_CFG`） | 本轮保留项目站姿base z=.3、thigh=.9、calf=-1.8、hip左右±.1，未采用上游高站姿；PD及动作尺度不变 |
| `mdp/reference_kinematics.py` | 当前Go2 MJCF及原有BlinkMimic FK | 足高按各足yaw方向的四个±0.015m点平均地面；射线起点的+20m不进入高度。想象的last时长／首次落地是接触概率连续代理，真实端读取原生传感器 |
| `mdp/terrains.py` | 原Ri-5036 HIM地形与PROOF `utils/terrains/terrains_cfg.py` | 保留原十类并末尾追加正反光滑金字塔坡，梯度0–0.45、平台2/3m；使用MjLab原生高度场，不复制作者额外roughness。课程保持原六级，整图居中引起原块y坐标平移-8m，局部几何不变 |
| 终止 | PROOF `mdp_cfg/terminations_cfg.py` | 倾角>1.5rad、base历史净力>5N为失败；20s超时与核心边界外4m为truncation。想象倾角软失败保留现有SuperMimic，独立T1a事件头用真实base接触标签训练，想象以其概率并入倾角失败。Parkour的gap与stepping_stones在世界base高度低于起跳台面0.25m时另行硬终止，并以0.05m温度加入想象软失败；其余族保持原口径 |

Go2资产、执行器PD、动作尺度、物理随机化、命令采样、行走表现课程及SuperMimic训练预算沿用本项目。参考实现为IsaacLab3／PhysX，本项目为MjLab1.6／MuJoCo；不将代码对拍或短时训练当作作者性能复现或真机验证。原资产与FK来源说明、`LICENSE_blinkmimic`保持原归属。

算法、加速与第三方许可见 [算法来源说明](../../../../agents/supermimic/NOTICE.md)，配置、运行与三输入导出接口见 [算法与任务说明](../../../../agents/README.md)。


## 手动重置采集步适配

`rl/mjlab_step.py` 根据 MjLab 1.6.0 的 `mjlab/envs/manager_based_rl_env.py::ManagerBasedRlEnv.step` 改写，仅调整由 adapter 完成手动重置时的 pending 索引处理；物理与 manager 顺序保留。来源：https://github.com/mujocolab/mjlab 。上游 Apache-2.0 许可副本见 `rl/LICENSE_mjlab`。此适配用于本任务的手动重置采集路径，未修改安装包。

## 二阶段 Parkour 来源

`mdp/parkour.py`、`parkour_terrains.py`、二阶段命令、课程和奖励，以及 `src/config/go2/go2_parkour_config.py` 对齐同一 `proof-loco@ae910b8` 的 Parkour 配方，原二阶段23项外追加路线A直行项，共24项；普通阶段的三个附加奖励在二阶段停用。离线几何、粗糙度和锐边源于 [LocoLab@37e567d](https://github.com/syw-robotics/LocoLab/tree/37e567d81ec0198a8984b5c5650cd4489d3a56d3)，纯几何原语源于 IsaacLab v2.3.0，代码和 BSD 许可位于 `tools/parkour_terrain/`。运行时仅读取打包资产，无 IsaacLab 依赖。

按用户要求，训练与离线构建统一使用当前九族地形与十级难度，移除离散障碍及金字塔上、下坡，默认布局为十行二十列；九族列数依次为金字塔上阶梯1、金字塔下阶梯2、直行上阶梯1、直行下阶梯1、跨栏2、沟壑6、攀爬4、高落差下阶梯1、梅花桩2。权重总和为1.00，梅花桩权重0.10；跨栏权重为来源值的两倍。沟壑六列中后三列的岛屿高度偏移由±5cm改为±15cm（相对中央平台），跨栏沿前进方向的主体厚度按用户要求随难度由40cm减至5cm，边缘半厚栏取对应主体厚度的一半；其余未说明的非梅花桩几何参数保持来源值。标准资产 `proof_parkour_17.npz` 使用当前地图，旧预设、离散障碍及金字塔坡生成器已删除；规范族号不重排，stepping_stones位于末尾。

梅花桩离线实现 `tools/parkour_terrain/stepping_stones.py` 改编自 [terrain-grounded-imagination@a64911f](https://github.com/leggedrobotics/terrain-grounded-imagination/blob/a64911fea91848189f4863af8ae004c2e376836c/tgi_anymal/src/tgi_anymal/env/terrains.py#L15-L88)，原版权2026 ETH Zurich，MIT许可副本见 `tools/parkour_terrain/LICENSE_TGI`。本项目按 Go2 尺度重标定桩宽、间隙和扰动。两种变体均为左右双列，直线和交错布局通过 `column_variants` 标为0和1，共用 `stepping_stones` 族号。`mdp/parkour.py::ResetParkourRoot` 沿用 MjLab 1.6.0 的 `envs/mdp/events.py::reset_root_state_uniform` 浮动基座采样方式，按地形列为梅花桩关闭横移和偏航扰动。几何尺寸和出生规则见[二阶段 Parkour](../../../../agents/README.md#二阶段-parkour)。取消虚拟底，统一使用1.5–2.5m深实体底，感知和碰撞共用真实表面；从锐边族与裁剪区移除梅花桩，保留gap式掉坑终止、前向命令及高程可见性。v4资产保留 `column_variants` 列变体元数据，删除虚拟底和独立碰撞探针字段。来源ANYmal-D／IsaacLab3／Newton与本项目Go2／MuJoCo不同，此修改为用户授权适配，不是原参数复现；训练通行与性能尚需实测。

质量／惯量及外力使用 MjLab 原生事件：肢体质量与惯量同比缩放，倍率在 [0.8,1.2] 对数均匀，区别于官方的均匀倍率；base 加减质量不同比缩放惯量；MuJoCo 无独立 restitution 参数，未构造对应项。模型输入保留摩擦、质心和编码器偏置的16维，并追加质量、PD、关节摩擦与armature的61维归一化动力学上下文，合计77维；不追加推搡输入。PD 力矩从实际每环境执行器参数恢复。上述为本项目适配差异，不代表与 PhysX 轨迹或训练效果等价。


## 路线 A 偏航与动力学适配

按用户批准采用Round3的r3_eq_ctx_var10_huber_imu10_fwd配方；这是本项目Go2/MjLab/SuperMimic适配，不是上游PROOF原样复现，也不代表全部偏航、转向及地形验收已通过。

1. 实际施加力矩从MjLab的qfrc_actuator按关节DoF读取，与JOINT_NAMES及joint_vel同为FL/FR/RL/RR、每腿hip/thigh/calf。actuator_ids通过MuJoCo actuator_trnid映射，PD gain/bias和限额同步对齐，joint_power_l1与评估机械功率采用真实同序乘积。
2. 教师使用任务提供的镜像置换/符号表作单次2B严格动作投影和机身线速度投影，历史统计成对更新；高程9×18只翻转y，mask不变。其余latent保持原分支，不额外添加分支一致性损失；Actor等变不证明原机器人动力学严格等变。检查点/model_id升为supermimic_proof_teacher_v4，旧v3严格拒载，无自动迁移。
3. Flat/Rough/Parkour统一context_dim=89，索引27保留地形族，28:89为61维动力学。base质量差/1.5、肢体质量相对差、kp/kd相对差、关节摩擦/0.2、armature差/0.01均按真实传动及DoF地址读取，仅进入WM/终止事件头；simulation_context=77、model_input_dim=411，Actor45×10+162+1与Critic285不扩。普通语义版本v5，Parkour v3。
4. 角速度跟踪variance=.10；追加|cmd_wz|<.05门控的sqrt(wz²+.01²)−.01直行Charbonnier项，权重−.5，两阶段共24项，真实与想象共用同一任务函数。Parkour cheat阈值保持.8rad。
5. Rough/Flat forward比例.20，Parkour保持.30；forward样本关闭heading P反馈，共用gyro观测噪声均匀半幅.10rad/s。奖励、噪声和命令的这些改动来自用户批准配方，不能从单种子比较推断每一项的独立因果收益。

真机长距离直走cmd_wz==0若需要抑制残余DR慢漂移，可在部署控制外环叠加低频IMU航向保持：cmd_wz_eff=clip(0.5*wrap_to_pi(yaw_ref−yaw_imu),−0.3,0.3)，yaw_ref取进入直行时的参考航向。该可选外环不属于训练MDP，本次不实现真机控制或声称实机验证。
