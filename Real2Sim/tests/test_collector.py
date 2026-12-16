"""Collector-log conversion checks."""

import csv

import numpy as np
import pytest

from Real2Sim.collector.convert_log import convert_log
from Real2Sim.config import JOINT_NAMES


def _write_collector_csv(path, timestep=0.005):
    fields = ["time_s"]
    for prefix in ("target_", "measured_", "velocity_", "torque_", "voltage_"):
        fields.extend(f"{prefix}{joint}" for joint in JOINT_NAMES)
    fields.extend(f"feedback_age_ms_{joint}" for joint in JOINT_NAMES)
    fields.append("cycle_jitter_ms")
    fields.extend(f"kp_{joint}" for joint in JOINT_NAMES)
    fields.extend(f"kd_{joint}" for joint in JOINT_NAMES)

    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index in range(3):
            row = {field: 0.0 for field in fields}
            row["time_s"] = index * timestep
            for joint in JOINT_NAMES:
                row[f"measured_{joint}"] = 0.1
                row[f"feedback_age_ms_{joint}"] = 2.0
            writer.writerow(row)


def test_converts_regular_collector_log_to_fit_npz(tmp_path):
    source = tmp_path / "collection.csv"
    _write_collector_csv(source, timestep=0.02)

    output = convert_log(source, tmp_path / "fit.npz", expected_timestep=0.02)

    with np.load(output) as data:
        assert data["time"].shape == (3,)
        assert data["target_position"].shape == (3, 12)
        assert data["measured_position"].shape == (3, 12)
        assert data["control_period_s"] == 0.02


def test_rejects_inconsistent_collector_timestep(tmp_path):
    source = tmp_path / "collection.csv"
    _write_collector_csv(source, timestep=0.02)

    with pytest.raises(ValueError, match="timestep must be 0.005 s"):
        convert_log(source, tmp_path / "fit.npz", expected_timestep=0.005)


def test_defaults_to_5ms_fit_data_and_rejects_excessive_jitter(tmp_path):
    source = tmp_path / "collection.csv"
    _write_collector_csv(source)

    output = convert_log(source, tmp_path / "fit.npz")

    with np.load(output) as data:
        assert data["control_period_s"] == 0.005

    with source.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    rows[1]["cycle_jitter_ms"] = "1.1"
    with source.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="Cycle jitter"):
        convert_log(source, tmp_path / "rejected.npz")
