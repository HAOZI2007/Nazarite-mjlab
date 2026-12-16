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

## IM6014 data collection

The standalone collector lives in `Real2Sim/collector/`. It uses an independent
configuration file and compiles against the IM6014 transport sources in
`Sim2Real/hardware/`; it does not edit or read the Sim2Real deployment config.
The requested motor cycle is 5 ms (200 Hz), but this rate must pass the
non-actuating hardware timing probe before any trajectory is run. Generate a
20-second chirp whose target speed stays inside the collector's default 8 rad/s
limit:

```sh
PYTHONPATH=. uv run --project Train/Nazarite python -m Real2Sim.chirp \
  --duration 20 --timestep 0.005 --min-frequency 0.1 --max-frequency 2.5 \
  --output data/xz2_chirp_targets.csv --format csv
```

Build and preview without opening any motor ports:

```sh
cmake -S Real2Sim/collector -B Real2Sim/collector/build
cmake --build Real2Sim/collector/build -j2
Real2Sim/collector/build/real2sim_collector --preview \
  Real2Sim/collector/xz2_collect.conf data/xz2_chirp_targets.csv
```

After confirming the configured four UART paths and motor IDs, measure whether
the IM6014 buses can sustain 200 Hz without enabling motor torque:

```sh
Real2Sim/collector/build/real2sim_collector --probe \
  Real2Sim/collector/xz2_collect.conf 5
```

The probe polls feedback with disabled commands, measures completed three-motor
serial sweeps, and sends STOP on exit. It passes only if each leg averages at
least 198 Hz, no cycle deadline is missed, and every measured serial sweep is
under 5 ms. A failed probe means this hardware path has not demonstrated a
reliable 5 ms acquisition period; do not start the chirp collection at that
rate.

Before collecting, edit the separate `xz2_collect.conf` with the actual UART
paths, motor ID layout, verified motor gains, and safety limits. `--run` first
holds the measured pose while ramping PD gains, then moves each joint along a
speed and acceleration limited smooth trajectory to the first target row. It
waits for all joints to remain within the configured position and speed
tolerances before starting the chirp timer and recording. The robot must be
securely supported throughout this active preposition stage. At startup, a
joint may begin up to `preposition.start_angle_margin_rad` beyond its configured
range; during preposition it must move inward and enter the normal range before
chirp recording can start. This margin does not change the operating range. Set
`calibration.file` to a frozen format version 2 calibration exported by the
project's motor calibration tool. By default, place a collector-specific copy
at `Real2Sim/collector/calibration/motor_offsets.txt`; the collector does not
read the Sim2Real deployment calibration path. The collector checks feedback
freshness, motor errors and warnings, temperature, measured torque, joint range
and speed, tracking error, target speed, and cycle jitter. It writes a CSV
without overwriting an existing file; `Ctrl+C`, communication faults, or a
safety limit cause it to stop the motors.

Only run `--run` after validating the physical setup, gains, limits, emergency
power disconnect, and a low amplitude preview with the robot safely supported:

```sh
Real2Sim/collector/build/real2sim_collector --run \
  Real2Sim/collector/xz2_collect.conf data/xz2_chirp_targets.csv \
  data/recordings/xz2_chirp_001.csv
```

The CSV stores timestamped XML-coordinate targets and measured positions, plus
velocity, feedback torque, voltage, motor temperatures, feedback ages, gains,
and cycle timing diagnostics. Convert a clean recording into the fitter's
NPZ format with the matching 5 ms timestep:

```sh
PYTHONPATH=. uv run --project Train/Nazarite \
  python -m Real2Sim.collector.convert_log \
  --input data/recordings/xz2_chirp_001.csv \
  --output data/recordings/xz2_chirp_001.npz --timestep 0.005
```

The converted file is ready for the fitting command below. The 200 Hz logger
identifies command delay in 5 ms increments, matching mjlab's 5 ms actuator
steps.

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
