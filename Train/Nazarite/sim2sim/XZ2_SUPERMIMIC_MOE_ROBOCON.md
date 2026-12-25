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

The policy consumes a 45-value proprioceptive frame and a five-frame history
in oldest-first order. The first frame is repeated across the history after
startup or reset. Policy control runs at 50 Hz while MuJoCo physics runs at
200 Hz. The frame matches the training order and scales: body angular velocity
times 0.25, projected gravity, command scaled by `(0.5, 1, 1)`, joint position
relative to the training default, joint velocity times 0.05, and the previous
unscaled action. Joint targets use the training defaults and the run's stance
precompensation, plus the actor action times 0.25.

To export another checkpoint from this run:

```bash
uv run --no-sync python -m sim2sim.xz2.supermimic_moe.export \
  --checkpoint logs/rsl_rl/Nazarite-XZ2-SuperMimic-Rough/2026-12-24_09-56-16/model_77000.pt
```

Use `--policy` to select another exported ONNX file and `--scene` to select a
different MuJoCo arena. `--headless --duration 2` runs a short non-visual
simulation for diagnostics.
