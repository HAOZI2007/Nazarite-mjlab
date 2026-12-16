"""Fit artifact and XZ2 training integration tests."""

import json

import numpy as np

from Real2Sim.config import NUM_PARAMETERS, PARAMETER_NAMES
from Real2Sim.integration import (
    apply_fit_to_xz2_training_cfg,
    export_parameter_bundle,
)


def _write_fit(path, delay=2, timestep=None):
    values = np.zeros(NUM_PARAMETERS)
    values[:12] = 0.025
    values[12:24] = 0.4
    values[24:36] = 0.02
    values[36:48] = np.linspace(-0.01, 0.01, 12)
    values[-1] = delay
    metadata = {} if timestep is None else {"timestep_s": timestep}
    np.savez(path, names=np.asarray(PARAMETER_NAMES), values=values, **metadata)


def test_exports_training_values_and_separate_runtime_review(tmp_path):
    parameters = tmp_path / "fit.npz"
    _write_fit(parameters)
    training_path, runtime_path = export_parameter_bundle(parameters, tmp_path / "out")
    training = json.loads(training_path.read_text(encoding="utf-8"))
    runtime = json.loads(runtime_path.read_text(encoding="utf-8"))

    assert training["command_delay_ms"] == 10.0
    np.testing.assert_allclose(
        training["randomization_ranges"]["armature"]["FL_hip_joint"],
        [0.0225, 0.0275],
    )
    assert runtime["requires_review_before_hardware_use"] is True
    assert "stand.target" in runtime["note"]


def test_fit_centers_xz2_training_randomization_and_delay(tmp_path):
    from nazarite.HIM.xz2.env_cfg import Nazarite_HIM_Complex_Terrain_XZ2

    parameters = tmp_path / "fit.npz"
    _write_fit(parameters)
    cfg = Nazarite_HIM_Complex_Terrain_XZ2(play=True)
    apply_fit_to_xz2_training_cfg(cfg, parameters)

    assert "real2sim_armature" in cfg.events
    assert "real2sim_viscous_damping" in cfg.events
    assert "real2sim_frictionloss" in cfg.events
    assert cfg.events["encoder_bias"].params["bias_ranges"]["FL_hip_joint"] == (
        0.005,
        0.015,
    )
    assert all(
        (actuator.delay_min_lag, actuator.delay_max_lag) == (2, 2)
        for actuator in cfg.scene.entities["robot"].articulation.actuators
    )


def test_20ms_fit_delay_maps_to_5ms_training_simulation_steps(tmp_path):
    from nazarite.HIM.xz2.env_cfg import Nazarite_HIM_Complex_Terrain_XZ2

    parameters = tmp_path / "fit_20ms.npz"
    _write_fit(parameters, delay=2, timestep=0.02)
    training_path, _ = export_parameter_bundle(parameters, tmp_path / "out_20ms")
    training = json.loads(training_path.read_text(encoding="utf-8"))
    cfg = Nazarite_HIM_Complex_Terrain_XZ2(play=True)
    apply_fit_to_xz2_training_cfg(cfg, parameters)

    assert training["command_delay_ms"] == 40.0
    assert training["identification_timestep_s"] == 0.02
    assert all(
        (actuator.delay_min_lag, actuator.delay_max_lag) == (8, 8)
        for actuator in cfg.scene.entities["robot"].articulation.actuators
    )
