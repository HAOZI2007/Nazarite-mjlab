# Nazarite 训练包

`nazarite` 是 `Train/Nazarite` 中的自定义机器人训练包，基于本地 `mjlab`
和 RSL-RL。任务注册入口是 `tasks/`，环境与 PPO 配置位于
`config/train_config/`，机器人实体配置位于 `config/robot_config/`。

## 框架代码

算法实现按框架归类，框架下的专用实现按机器人归类。跨机器人复用的实现放在
`common/`。通用机器人 MDP 函数放在根目录 `common/mdp/`。

```text
nazarite/
├── HIM/
│   ├── common/
│   │   ├── mdp/              # HIM 数值处理和终止观测
│   │   └── rl/               # HIM runner
│   ├── xz1/                  # XZ1 专用 HIM MDP、teacher 和 runner 依赖
│   └── xz2/                  # XZ2 独立环境、地形和课程实现
├── FRNet/
│   ├── common/
│   │   ├── mdp/              # FR-Net 动作、观测、奖励和终止函数
│   │   └── rl/               # FR-Net actor 和 PPO 算法
│   └── xz1/                  # XZ1 恢复状态、reset 和 runner
├── WTW/common/mdp/           # WTW 行为命令与奖励
├── TGI/
│   └── xz1/                  # XZ1 TGI 模型、MDP、训练器和仿真适配
├── WMP/
│   ├── common/
│   │   ├── mdp/              # WMP 专用观测、奖励、课程和终止函数
│   │   └── rl/               # World Model、AMP、Replay 和训练 runner
│   └── xz1/                  # XZ1 WMP 数据集契约与处理
├── common/mdp/               # 多框架共用的命令、奖励、事件与观测
├── config/
│   ├── robot_config/         # 机器人模型、执行器和初始状态
│   └── train_config/         # 按机器人组织的任务环境与算法配置
├── scripts/                  # 按机器人组织的采集、训练辅助和评估入口
└── tasks/                    # 按机器人注册 mjlab 任务
```

当前框架与机器人实现对应关系如下。

| 框架 | 机器人 | 代码位置 | 用途 |
|---|---|---|---|
| HIM | XZ1、Go2 | 共享 runner/MDP 在 `HIM/common/`，机器人环境配置在 `config/train_config/<robot>/` | 环境配置按机器人组合，XZ1 教师地形也被 WMP 数据采集使用。 |
| HIM | XZ1 | `HIM/xz1/` | XZ1 地形 teacher、接触检测和训练诊断。 |
| HIM | XZ2 | `HIM/xz2/` | XZ2 独立地形、课程、接触、环境和 PPO 配置。 |
| WTW | Go2、XZ1 | `WTW/common/mdp/`，任务配置按机器人组织 | Walk These Ways 行为命令和奖励。 |
| FR-Net | Go2 | `FRNet/common/`，配置在 `config/train_config/go2/frnet/` | FR-Net actor、PPO 和 Go2 平地/地形恢复任务。 |
| FR-Net | XZ1 | `FRNet/xz1/`，配置在 `config/train_config/xz1/frnet_env_cfg.py` | XZ1 起身动作、跌落 reset 和恢复 runner。 |
| TGI | XZ1 | `TGI/xz1/` | TGI 专用训练流程及 XZ1 仿真适配。 |
| WMP | Go2 | `WMP/common/`，任务配置在 `config/train_config/go2/` | WMP+HIM 环境和训练 runner。 |
| WMP | XZ1 | `WMP/common/`、`WMP/xz1/`，任务配置在 `config/train_config/xz1/` | 教师数据采集、世界模型预训练、蒸馏、评估和学生策略。 |

`<framework>/common/` 仅用于该框架内跨机器人复用的组件，根目录 `common/` 用于
跨框架通用逻辑。环境配置和任务入口保留在
`config/train_config/<robot>/` 与 `tasks/<robot>/`，便于同一机器人组合 HIM、
WTW、WMP、TGI 或 FR-Net 配置。新增代码应直接从框架目录导入实现模块。旧的
根级 `mdp/`、`rl/` 包仅留有既存兼容入口，不再承载训练实现。

## 注册与运行

`Train/Nazarite/pyproject.toml` 将 `nazarite` 注册为 `mjlab.tasks` 插件。
从 `Train/Nazarite` 目录执行：

```bash
uv run list-envs
uv run train <task-id>
uv run play <task-id> --checkpoint_file <checkpoint-path>
```

任务 ID 和配置工厂定义在 `tasks/<robot>/`。机器人配置提供模型实体，训练配置
组装环境和 runner，MDP 函数负责观测、奖励、命令、随机化、终止和课程。

## TGI for XZ1

```bash
uv run train Nazarite-TGI-XZ1 --env.scene.num-envs 1024 --agent.max-iterations 30000
```

训练器实现和详细模型、数据、checkpoint 说明见 [TGI/XZ1 README](TGI/xz1/README.md)。

## XZ2 HIM

XZ2 HIM 任务 ID 为 `Nazarite-HIM-Complex-Terrain-XZ2`。运行和模型配置说明见
[HIM/XZ2 README](HIM/xz2/README.md)。

## 兼容路径

现有兼容入口按原样保留。新增框架实现请引用 `HIM/`、`FRNet/`、`WTW/`、
`TGI/<robot>/` 或 `WMP/common/`、`WMP/<robot>/` 下的新路径。任务 ID、环境参数
和 checkpoint 格式不因目录整理而改变。
