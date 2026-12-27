# XZ2 SuperMimic-MoE Sim2Sim

This deployment runs the `Nazarite-XZ2-SuperMimic-Rough` policy from
`2026-12-27_14-20-59` in the `Robocon2027.xml` arena. The exported actor is
`sim2sim/xz2/supermimic-moe/policy.onnx`, from checkpoint `model_70000.pt`.

Start it from `Train/Nazarite` with or without a gamepad:

```bash
./run_xz2_supermimic_moe_robocon.sh
```

The launcher selects a gamepad and enables W/A/S/D plus arrow-key control if
no gamepad is detected. `W/S` controls forward speed, `A/D` controls lateral
speed, and the arrow keys control yaw. Press `R` to reset the robot and policy
history. For fixed velocity commands, run headless with a duration and pass `--vx`, `--vy`,
and `--yaw`. The speed limits can be changed with `--max-vx`, `--max-vy`, and
`--max-yaw`.

New policies use five 47-value frames in oldest-first order. The input contains
angular velocity, projected gravity, joint offsets, joint velocities, previous
action, command and gait phase (sine and cosine). The phase clock resets with
the policy and follows the period and standing threshold in the ONNX metadata.
The first frame fills all five history slots on reset. Policy control runs at
50 Hz and MuJoCo physics at 200 Hz.

The bundled actor uses 235 inputs. Each leg uses hip/thigh/shank gains
Kp 32.5/32.5/35.5, Kd 1.9/1.9/1.8 and action scales 0.25/0.5/0.5.
The nominal armature is 0.025392063 kg·m², torque limit ±31.7 N·m and
substep velocity limit ±15 rad/s. Training delay and gain randomization
are disabled in sim2sim. Targets are relative to the default joint angles.

Rebuild the default files from the local training run with
`uv run --no-sync python -m sim2sim.xz2.supermimic_moe.export`.

To export a new checkpoint into a separate directory, set CHECKPOINT to its path.

```bash
uv run --no-sync python -m sim2sim.xz2.supermimic_moe.export \
  --checkpoint "$CHECKPOINT" --output /tmp/xz2-supermimic
./run_xz2_supermimic_moe_robocon.sh --policy /tmp/xz2-supermimic/policy.onnx
```

Use `--policy` to select another exported ONNX file and `--scene` to select a
different MuJoCo arena. `--headless --duration 2` runs a short non-visual
simulation for diagnostics.
