# XZ2 SuperMimic port attribution
The notes below describe the source task before the standalone CTS adaptation. See [the CTS README](../README.md) for current behavior.

The algorithm implementation in `../common/supermimic/` and the task pipeline
in this directory are adapted from the local `quadruped_supermimic-main`
checkout. Keep upstream attribution and license files with copied components.

The task code began as the upstream Go2 SuperMimic task. Robot-specific
configuration and kinematics were rewritten for Nazarite's XZ2 MJCF and asset
configuration. This port keeps the source task's latent world model, imagined
rollouts, rewards, command handling, replay, runner, checkpoint, and playback
structure. The MoE actor and critic are loaded from the existing
`common/rl/SuperMimic-Moe/modules` implementation.

The policy contract is 5 frames of 47-D proprioception, 12 joint actions, a
32-D L2-normalized latent feature, and an auxiliary 3-D body-velocity estimate.
The velocity estimate is supervised by the task and is not privileged policy
input. XZ2 joints are ordered FL, FR, RR, RL, with hip, thigh, and shank within
each leg.

The XZ2 adapter and environment wiring require runtime validation in the
Nazarite MjLab environment before beginning a long training run.
