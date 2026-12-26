# XZ2 SuperMimic-MoE Sim2Sim

This deployment runs the `Nazarite-XZ2-SuperMimic-Rough` policy from
`2026-12-24_09-56-16` in the `Robocon2027.xml` arena. The exported actor is
`sim2sim/xz2/supermimic-moe/policy.onnx`, from checkpoint `model_77000.pt`.

Start it from `Train/Nazarite` with a gamepad connected:

```bash
./run_xz2_supermimic_moe_robocon.sh
```

The launcher selects a gamepad and enables W/A/S/D plus arrow-key control if
no gamepad is detected. `W/S` controls forward speed, `A/D` controls lateral
speed, and the arrow keys control yaw. Press `R` to reset the robot and policy
history. For fixed velocity commands, omit `--gamepad` and pass `--vx`, `--vy`,
and `--yaw`. The speed limits can be changed with `--max-vx`, `--max-vy`, and
`--max-yaw`.

New policies use five 47-value frames in oldest-first order. The input contains
angular velocity, projected gravity, joint offsets, joint velocities, previous
action, command and gait phase (sine and cosine). The phase clock resets with
the policy and follows the period and standing threshold in the ONNX metadata.
The first frame fills all five history slots on reset. Policy control runs at
50 Hz and MuJoCo physics at 200 Hz.

The bundled 225-input ONNX still selects the legacy scaled 45-value frame.
The current controller uses default-angle targets and does not restore the
older stance compensation. Export a fresh 47-value checkpoint for validation.

To export a new checkpoint into a separate directory, set CHECKPOINT to its path.

```bash
uv run --no-sync python -m sim2sim.xz2.supermimic_moe.export \
  --checkpoint "$CHECKPOINT" --output /tmp/xz2-supermimic
./run_xz2_supermimic_moe_robocon.sh --policy /tmp/xz2-supermimic/policy.onnx
```

Use `--policy` to select another exported ONNX file and `--scene` to select a
different MuJoCo arena. `--headless --duration 2` runs a short non-visual
simulation for diagnostics.
