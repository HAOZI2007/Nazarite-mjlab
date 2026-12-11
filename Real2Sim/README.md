# XZ2 Real2Sim system identification

This package fits XZ2 actuator dynamics with the project-owned CMA-ES and
mjlab's MuJoCo Warp simulator. Each candidate in a CMA-ES population runs in
its own simulation world, so the expensive replay is evaluated in parallel.
The fitter identifies per-joint armature, viscous damping, friction loss,
encoder bias, and a shared command delay in 5 ms steps. PD gains and torque
limits stay fixed to the XZ2 training configuration.

## Generate an XZ2 chirp

From the repository root, generate the default 20 second, 5 ms sampled,
0.1–10 Hz target trajectory:

```sh
PYTHONPATH=. uv run --project Train/Nazarite python -m Real2Sim.chirp \
  --output data/xz2_chirp_targets.npz
```

The default joint excursions are half the conservative baseline amplitudes:
0.125 rad at the hip, 0.25 rad at the thigh, and 0.5 rad at the shank. The
generator checks the XZ2 XML joint limits before saving. The file contains
command targets only; the robot collector must add timestamped measured joint
positions to produce a fitting recording.

## Recording format and fitting

Save synchronized arrays as an `.npz` file:

- `time`: seconds, uniformly sampled at 0.005 s.
- `target_position`: commanded joint positions in radians, shape `(samples, 12)`.
- `measured_position`: measured joint positions in radians, shape `(samples, 12)`.
- Columns must follow `JOINT_NAMES` in `config.py`.

Run the fitter from the repository root:

```sh
PYTHONPATH=. uv run --project Train/Nazarite python -m Real2Sim.fit \
  --data data/xz2_recording.npz \
  --validation-data data/xz2_validation.npz \
  --output logs/real2sim/xz2 \
  --population-size 128 \
  --generations 100
```

The evaluator creates one mjlab world per population member and defaults to
CUDA when available. Use `--device cpu` to force CPU execution. The fit saves
`best_parameters.npz`, `history.csv`, `xz2_training_parameters.json`, and
`xz2_runtime_review.json`. With validation data, it also saves replay arrays,
per-joint metrics, a JSON summary, and a measured/target/simulated comparison
plot under `validation/`.

## Inspect and use the fit

Replay a fit on any recording without running CMA-ES:

```sh
PYTHONPATH=. uv run --project Train/Nazarite python -m Real2Sim.diagnostics \
  --data data/xz2_validation.npz \
  --parameters logs/real2sim/xz2/best_parameters.npz \
  --output logs/real2sim/xz2/validation
```

Review the per-joint RMSE and overlay plot, and compare the validation error
with the target-versus-measured error. A lower validation score is evidence
that the fitted model predicts a separate command sequence; it is not by
itself a hardware safety check.

To center XZ2 HIM training randomization around the identified values, call
the helper after constructing the environment config and before creating the
environment:

```python
from Real2Sim.integration import apply_fit_to_xz2_training_cfg
from nazarite.HIM.xz2.env_cfg import Nazarite_HIM_Complex_Terrain_XZ2

env_cfg = Nazarite_HIM_Complex_Terrain_XZ2()
apply_fit_to_xz2_training_cfg(env_cfg, "logs/real2sim/xz2/best_parameters.npz")
```

This sets startup randomization ranges for armature, damping, friction loss,
and encoder bias, and sets actuator command delay to the fitted delay. It
keeps the policy stance target and PD gains separate. The runtime review JSON
is a human review artifact: check the encoder bias sign against the motor
calibration and stance compensation before considering hardware changes.

This package generates chirp targets and fits logged data; it does not connect
to the robot SDK or implement real-time command transport and logging. Run
hardware excitation through the project's safety-limited collector and verify
the resulting recording before fitting or deployment.
