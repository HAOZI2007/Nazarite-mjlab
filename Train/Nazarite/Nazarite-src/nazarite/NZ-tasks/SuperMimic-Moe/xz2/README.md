# XZ2 SuperMimic-MoE

This task ports the upstream SuperMimic task pipeline to the Nazarite XZ2
asset. Shared algorithm modules live in `../common/supermimic/`. XZ2 task
configuration, differentiable state and kinematics, MjLab environment
adapter, runner, training, checkpoint, deployment, and playback code live in
their corresponding folders here.

The policy consumes a rolling history of five 45-D proprioceptive frames
(225 history values) and outputs twelve joint actions. Its MoE encoder predicts a 32-D latent feature
and a 3-D body-frame linear velocity. Only the 32-D latent feature receives
L2 normalization. The velocity estimate is trained against the simulator's
same-step body velocity.

From `Train/Nazarite`, launch the flat task with
`uv run python Nazarite-src/scripts/train_xz2_supermimic.py Nazarite-XZ2-SuperMimic-Flat --device cuda:0 --num-envs 1024`.
For rough terrain, use `Nazarite-XZ2-SuperMimic-Rough`. Reduce `--num-envs`
for smaller GPUs.

## Joint commands

The actor output and previous-action observation are unscaled and unclipped.
For each joint, apply the action scale and add the default joint angle, then
clamp the encoder target to the XZ2 XML bounds. MjLab subtracts the randomized
encoder bias after this clamp. Zero action commands the default pose. Retrain
before deploying with this mapping. Old compensated checkpoints use a different
action origin.

## Configuration

The defaults are defined in `config/xz2_supermimic_config.py`. This is the
main place to change network sizes, optimizer settings, environment count,
command sampling, observation noise, reset ranges, rewards, and terrain
curriculum settings. Flat and Rough use the same XZ2 configuration. The task
ID selects `terrain.mode`: Flat uses a plane, while Rough builds the Ri-5036
tile map and its terrain families from `mdp/terrains.py`.

The command-line options are declared in `config/train_cfg.py`. CLI values
override the defaults for runtime settings such as `--num-envs`,
`--max-iterations`, `--save-interval`, `--device`, and `--task-config`.
For example:

```bash
uv run python Nazarite-src/scripts/train_xz2_supermimic.py \
  Nazarite-XZ2-SuperMimic-Rough --device cuda:0 --num-envs 512 \
  --max-iterations 10000
```

For a persistent set of task overrides, pass a JSON file with
`--task-config path/to/settings.json`. It can contain only the fields to
override, for example:

```json
{
  "env": {"num_envs": 512},
  "commands": {
    "rel_forward_envs": 0.1,
    "forward_only_speed_range": [0.3, 0.7]
  }
}
```

The selected task ID sets the terrain mode when training starts. A checkpoint
run automatically reads the `task_config.json` saved beside that checkpoint.
To change obstacle geometry or terrain proportions, edit
`mdp/terrains.py`. The high wall and transverse platform always use forward
commands. Other Rough terrain families use the configured fraction of forward
commands and keep omnidirectional samples for the remaining environments.

The XZ2 forward-kinematics implementation reads link transforms and joint axes
from `nazarite/config/robot_config/xz2_cfg.py`'s MJCF. The policy history order
is FL, FR, RR, RL, and each leg uses hip, thigh, shank order.

The CPU smoke check built both Flat and Rough environments, reset them, and
stepped the XZ2 adapter once. The resulting state, memory, and reward tensors
had the expected shapes and finite values. The SuperMimic runner also built
with a 45-D frame, five-frame history, and 12-D action.

This does not validate CUDA execution, long-run training stability, learned
velocity accuracy, or locomotion performance. Check those on the target GPU
with a short training run before increasing the training budget.
