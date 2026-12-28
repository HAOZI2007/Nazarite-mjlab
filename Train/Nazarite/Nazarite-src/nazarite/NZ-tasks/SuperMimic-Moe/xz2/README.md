# XZ2 SuperMimic-MoE

This task ports the upstream SuperMimic task pipeline to the Nazarite XZ2
asset. Shared algorithm modules live in `../common/supermimic/`. XZ2 task
configuration, differentiable state and kinematics, MjLab environment
adapter, runner, training, checkpoint, deployment, and playback code live in
their corresponding folders here.

The policy consumes a rolling history of five 47-D frames
(235 history values) and outputs twelve joint actions. Its MoE encoder predicts a 32-D latent feature
and a 3-D body-frame linear velocity. Only the 32-D latent feature receives
L2 normalization. The velocity estimate is trained against the simulator's
same-step body velocity.

Each frame contains body angular velocity (3), projected gravity (3), biased
joint position offsets (12), joint velocities (12), previous raw action (12),
velocity command (3), and sine and cosine of gait phase (2). The phase clock
runs continuously with a 0.6 s period. When the latest planar command norm
plus absolute yaw command is at most 0.1, the actor masks both phase features
in all five frames before normalization. This also applies to velocity
estimation, normalization statistics and exported policies. The 262-D critic
keeps its phase clock.

The world model consumes 239 features and predicts 80 values. It retains foot
friction, base COM offsets and encoder biases. Randomized masses, PD gains
and torque limits remain in the simulator. The model no longer receives those
49 parameters or predicts self-collision force. Physical collisions still
apply. The packed transition has 129 physical, 61 memory, 3 command and 28
context values. The extra 19 memory values track standing statistics only.
The actor, critic and world model keep their original input widths. Training
rebuilds the replay buffer when resuming. A world model with incompatible
parameter shapes still starts a new warmup. Old 47-D policies retain their original
phase handling and speed behavior for playback.

## Flat-ground commands and rewards

Flat training and the `flat` family in Rough share the same command mixture.
Each draw selects standing (15%), slow straight travel (25%, 0.11–0.30 m/s),
normal straight travel (25%, 0.30–1.00 m/s) or omnidirectional travel (35%).
Both straight branches suppress heading feedback. Other terrain families
retain their previous distributions, including directed obstacle commands.

When the absolute longitudinal command exceeds 0.1 m/s, the stuck penalty
uses signed body speed along the requested direction. On flat ground the
threshold is `min(0.1, 0.4 * abs(command_x))` and the sigmoid width scales
with the threshold. Elsewhere these values stay at 0.1 and 0.05 m/s.
Real and imagined transitions use the same 29 logged reward terms.

- Flat pitch keeps a ±2° deadband. The reward rate is
  `-2 * (max(abs(pitch_deg) - 2, 0) / 12)^2`. A 6° tilt costs 0.222 per
  second in either direction. The scale is `reward.flat_pitch_scale_deg`.
- During flat walking, `flat_pose` replaces `pose` with weight 0.8 and
  hip/thigh/shank standard deviations of 0.15/0.30/0.40 rad. The existing
  velocity tracking gate applies to both terms.
- Standing on flat ground penalizes unequal vertical force shares
  (`stand_load_balance`, −0.5) and shares below 10% per foot
  (`stand_foot_support`, −0.3). A smooth braking gate fades from full
  weight at 0.10 m/s to zero at 0.50 m/s using planar speed plus absolute
  yaw rate times 0.25 m. Foot slip retains its original weight of −0.1.
- The same gate weights two exponentially weighted population variances
  with a 0.12 s time constant. `stand_action_variance` averages variance
  over 12 raw actions (weight −3). `stand_load_variance` averages variance
  over four absolute vertical foot forces divided by 40 N (weight −1).
  Tracking each force captures synchronized bouncing even at equal shares.
  The first eligible step initializes the means without a penalty. A moving
  command, non-flat terrain, a reset or starting speed at or above 0.5 m/s
  clears the window. Real and imagined steps update the same statistics.

In TensorBoard, compare `task/flat_low_speed_draws` with
`task/flat_command_draws` over the same window to measure the sampling mix.
`task/flat_low_speed_fraction` measures occupancy per control step.
`task/flat_standing_min_load_share` averages the lightest foot's share
across flat standing rows, returning zero when no such rows exist.
`task/flat_env_fraction` measures the fraction of active environments on
flat terrain. See `Reward_Rate/stand_action_variance`,
`Reward_Rate/stand_load_variance` and `Reward_Rate/flat_pitch` for weighted
rates averaged over all rows, including rows outside the gates.

New training and training resumed from a pre-change snapshot enable these
settings by default. Use `--flat-walk-enabled False` for the original
behavior. New snapshots store the selected flag. Playback of old snapshots
preserves the original sampling and scores.

From `Train/Nazarite`, launch the flat task with
`uv run python Nazarite-src/scripts/train_xz2_supermimic.py Nazarite-XZ2-SuperMimic-Flat --device cuda:0 --num-envs 1024`.
For rough terrain, use `Nazarite-XZ2-SuperMimic-Rough`. Reduce `--num-envs`
for smaller GPUs.

## Joint commands

The task's control section sets the nominal hip and thigh gains to 32.5/1.9
and shank gains to 35.5/1.8. Startup randomization scales these gains and the
31.7 N·m nominal torque limit. The position command delay is sampled every
four physics steps, from zero to three 5 ms steps, with hold probability zero.
On reset, only the affected rows receive a fresh delay history seeded with
the zero-action target. This leaves the other rows' delay clocks unchanged.
The soft position limit factor is 0.95.

After each implicitfast step the robot caps all twelve hinge speeds at
15 rad/s and corrects the excess angle integrated during that step. This
kinematic cap also affects externally driven motion. The model constrains
predicted speeds and joint travel over each 20 ms control interval. Sim2sim
reads nominal gains and the cap from new exports, without training-time delay
randomization.

The actor output and previous-action observation are unscaled and unclipped.
The default scales per leg are 0.25 for hip, 0.5 for thigh and 0.5 for shank.
Sim2sim reads the twelve scales from the exported ONNX metadata.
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

### Training budget for 1024 environments

Collection alternates between two and three steps per environment, averaging
2,560 new transitions per iteration. Each iteration samples five batches of
512 eight-step windows for the world model and rolls out 512 imagined trajectories
of 32 steps. This gives 6.4 imagined steps per new real transition over each
pair of iterations. The startup field `utd` counts policy updates per vectorized
control step. The field `imag_steps_per_real` compares transition counts.

New Rough runs decay to 10% at iteration 60,000, after 153.6 million new
transitions excluding prefill. Flat retains 3% at iteration 40,000. The
training limit remains 100,000. Use `--lr-decay-iterations` to change
the cosine decay duration independently of
`--max-iterations`. Changing `--num-envs` alone leaves the batches and
schedule fixed. Resuming uses the saved task configuration by default.

On `--continue-run True`, changing the decay duration keeps the original
end calculation (cycle start plus duration). The remaining cosine starts
at the checkpoint's executed base rate and ends at the configured floor,
capped at the resumed rate. An unchanged duration continues the curve,
including any saved anchor, rollback factor and ramp. For example, extending
a cycle that began at 50,000 to 40,000 iterations at checkpoint 63,000
decays over the remaining 27,000 iterations through 90,000. Starting a
new cycle explicitly with `--wall-finetune True` resets the schedule.

The command-line options are declared in `config/train_cfg.py`. CLI values
override the defaults for runtime settings such as `--num-envs`,
`--max-iterations`, `--save-interval`, `--device`, and `--task-config`.
For example:

```bash
uv run python Nazarite-src/scripts/train_xz2_supermimic.py \
  Nazarite-XZ2-SuperMimic-Rough --device cuda:0 --num-envs 1024 \
  --max-iterations 40000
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
`mdp/terrains.py`. Start a new run to use the ten-row defaults. A saved
six-row configuration still builds six rows.

### Rough terrain curriculum

The eight terrain families use levels 0–9. Each environment starts at level
0–3 on walls, 0 on flat ground and 0–1 elsewhere. It keeps separate levels
and streaks when switching families. Use `--continue-run True` with `--resume`
to restore these records and sampling statistics. Playback samples tiles
independently and has no early wall timeout.

Wall and platform episodes start facing world +X. The inverted pyramid
(`stairs_down`) starts at the bottom, so it trains climbing. By default,
`commands.uphill_forward_fraction` selects 70% of its episodes for the same
directed training. The selection lasts through command resampling. Directed
episodes use 0.3–1.0 m/s, zero lateral speed and heading correction toward
+X. Other samples retain the usual command distribution.

- The body must finish at least 0.4 m beyond the far wall face without
  bypassing the wall sideways. When the body stays beyond this line and
  both hind feet stay beyond the wall for one second, training ends that
  episode early as a successful timeout. A fall takes priority. The regular
  20-second limit keeps its original final-position check.
- To climb a platform or inverted staircase, the body must reach the top
  region with at least one front and one hind foot supporting it there for
  0.2 s continuously. Walking on after landing preserves the result.
  A fall invalidates the episode.
- Walls need two consecutive successes to advance and four failures to drop.
  Ramps and platforms use three and four. Stairs and grids use two and three.
  Ramps and ordinary terrain use distance thresholds. At level 9, mastering
  a staircase or grid revisits level 0 with 20% probability or levels 5–9
  otherwise. Ramps, walls and platforms stay at the top after promotion.

After 160 active episodes across all environments, each reset samples a
family in proportion to its base weight times `0.25 + 1 - success_ema`.
The moving average starts at 0.5 and updates with weight 0.05 for each
batch of active episodes in that family. In TensorBoard, compare
`TerrainTraversalSuccess` (task completion), `TerrainSuccess` (survival)
and `TerrainLevel` for the completed family. The logged level is the actual
row attempted before promotion.

Walls have a 15% base probability and at least 12% of the normalized
adaptive draw probability. With flat walking enabled, Rough training
reserves at least `ceil(terrain.flat_min_fraction * num_envs)` active flat
rows (default 15%, or 154 of 1,024). This also applies at startup and
checkpoint restore. After adaptive draws, only rows about to reset can
be reassigned to meet the floor. Non-wall draws are reassigned first.
Set the fraction to zero to disable the floor. After initial spawning,
20% of eligible wall draws try one or two levels above the regular row.
Such trials contribute to the success average without changing the regular
row or streaks.

### Fine-tuning an existing Rough policy on walls

From `Train/Nazarite`, set `CHECKPOINT` to the path of a Rough checkpoint.
For a checkpoint at iteration 50,000, run

```bash
uv run python Nazarite-src/scripts/train_xz2_supermimic.py \
  Nazarite-XZ2-SuperMimic-Rough --device cuda:0 --num-envs 1024 \
  --resume "$CHECKPOINT" --continue-run True --wall-finetune True \
  --max-iterations 70000
```

This starts a new 20,000-iteration cosine schedule at the restored iteration.
The base rate decays from 1e-4 to 1e-5. The default actor multiplier is 4.
Wall draws use levels 3–5, 6–7 and 8–9 with probabilities 20%, 50% and 30%,
uniform within each group. The regular wall level and streaks are preserved.
Other families keep their own curricula. The new run saves the sampling mode
and schedule origin. To continue that run, omit `--wall-finetune True` so
the decay clock keeps advancing. Passing it again starts another cycle.

The XZ2 forward-kinematics implementation reads link transforms and joint axes
from `nazarite/config/robot_config/xz2_cfg.py`'s MJCF. The policy history order
is FL, FR, RR, RL, and each leg uses hip, thigh, shank order.

The CPU smoke check built both Flat and Rough environments, reset them, and
stepped the XZ2 adapter once. The resulting state, memory, and reward tensors
had the expected shapes and finite values. The SuperMimic runner also built
with a 47-D frame, five-frame history, and 12-D action.

This does not validate CUDA execution, long-run training stability, learned
velocity accuracy, or locomotion performance. Check those on the target GPU
with a short training run before increasing the training budget.
