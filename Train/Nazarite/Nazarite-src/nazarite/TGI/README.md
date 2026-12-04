# TGI for XZ1 on MJLab

This package ports Terrain-Grounded Imagination (TGI) to the XZ1 task in MJLab.
The reference world-model, foothold-prediction, imagined-policy, and critic
updates remain in `training/trainer.py`. `env/mjlab_sim.py` adapts MJLab state,
actions, contact sensors, reset handling, and terrain sampling to the simulator
contract used by that trainer.

The task is registered as `Nazarite-TGI-XZ1`. From `Train/Nazarite/mjlab`, run:

```sh
uv run train Nazarite-TGI-XZ1 --env.scene.num-envs 1024 --agent.max-iterations 30000
```

Training uses the body-frame velocity command `(vx, vy, wz)` for policy inputs,
world-model context, and velocity-tracking rewards. The terrain sampler scores
an episode by net displacement from its spawn: it compares walked distance with
80% of the expected commanded travel distance, capped at half a terrain tile.
Expected travel distance is the accumulated linear command speed times control
time plus the current command speed times the remaining episode time. For
expected travel below 1 m, surviving the episode counts as success. Training
episodes last 8 s.

The MuJoCo physics timestep is 5 ms with four physics steps per policy action,
so the control period is 20 ms.

TGI owns its optimization loop and command-line options. The task runner passes
the registered MJLab environment into that loop, uses the number of environments
and seed from the MJLab task configuration, and writes checkpoints under
`logs/tgi/xz1` (or the runner's supplied log directory). `last.pt` is the resume
checkpoint; `ckpt_<iteration>.pt` contains the deployable policy, foothold
predictor, and velocity estimator.

## Synchronized velocity estimator

The velocity estimator is part of this same TGI training task. Its input is a
four-frame history of the XZ1 57-D sensor/action frame: IMU acceleration,
angular velocity, projected gravity, sine/cosine joint positions, joint
velocities, and the applied normalized joint action. The target is the
privileged base-frame linear velocity in m/s. Rollouts add the aligned history
and target to the TGI replay buffer; each training iteration performs the
estimator's supervised update alongside the reference TGI updates. The policy
receives estimated velocity in both simulator observations and imagined
observations. The estimator's normalization statistics, weights, and optimizer
state are checkpointed with TGI.

The standalone `estimator/collector.py` and `estimator/train.py` utilities remain
available for dataset experiments. They are not required by the registered TGI
task and do not create a separate training task.

## Layout

- `env/`: MJLab simulator adapter for XZ1.
- `mdp/`: heightmap, terrain support field, XZ1 observations, kinematics, and
  TGI reward functions.
- `world_model/`: contact-force dynamics model, policy, critic, and replay.
- `foot_pred/`: foothold predictor and its labels/trainer.
- `training/`: reference TGI trainer, rollout collector, optimizer, and logger.
- `estimator/`: synchronized velocity estimator plus optional dataset tools.

`UPSTREAM_LICENSE` and `THIRD_PARTY_LICENSE_ANYMAL.txt` retain the source
licenses.
