# Copyright (c) 2026-2027 zh
"""内容：核对默认梅花桩资产与生成器的左右双列、平台中线及纵向相位。"""

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest

parkour_terrain_cfg = import_module(
    "nazarite.NZ-tasks.Supermimic-proof.tools.parkour_terrain.presets"
).parkour_terrain_cfg


ASSET = Path(__file__).resolve().parents[1] / "assets/terrains/proof_parkour_17.npz"


@pytest.mark.parametrize("level", range(10))
@pytest.mark.parametrize("column,staggered", [(18, False), (19, True)])
def test_two_stone_lanes(level, column, staggered):
    terrain = parkour_terrain_cfg()
    cfg = terrain.sub_terrains["stepping_stones"]
    cfg.size, cfg.column, cfg.staggered = terrain.size, column, staggered
    with np.load(ASSET) as asset:
        cfg.seed = int(asset["seed"])
        meshes, origin = cfg.function(asset["difficulties"][level, column], cfg)
        boxes = asset[f"r{level}c{column}"]
        np.testing.assert_equal(asset["column_variants"][column], int(staggered))
        np.testing.assert_allclose(asset["origins"][level, column], origin)
        np.testing.assert_allclose(
            boxes[:, :4], [mesh.bounds[:, :2].ravel() for mesh in meshes]
        )

    platform, stones = boxes[0], boxes[2:]
    cx, cy = origin[:2]
    np.testing.assert_allclose((platform[:2] + platform[2:4]) / 2, (cx, cy))
    np.testing.assert_allclose(
        [stones[:, 1].min(), stones[:, 3].max()], platform[[1, 3]]
    )
    x, y = ((stones[:, :2] + stones[:, 2:4]) / 2 - origin[:2]).T
    side = stones[0, 2] - stones[0, 0]
    half_pitch = platform[3] - cy - side / 2
    np.testing.assert_allclose(np.abs(y), half_pitch)
    np.testing.assert_array_less(side / 2, np.abs(y))
    np.testing.assert_array_less(np.abs(x) + side / 2, cx)

    # 去除随机位移后，直线两列同相，交错两列相差半个节距。
    cfg.shift_range = (0.0, 0.0)
    meshes, _ = cfg.function(level / cfg.num_levels, cfg)
    centers = np.array([mesh.bounds.mean(axis=0) for mesh in meshes[2:]])
    left = centers[centers[:, 1] > cy, 0]
    right = centers[centers[:, 1] < cy, 0]
    pitch = right[1] - right[0]
    phase = (left[0] - right[0]) / pitch
    np.testing.assert_allclose(
        abs(phase - round(phase)), 0.5 if staggered else 0.0, atol=1e-10
    )

    # 交错地块前端右桩先到，后端左桩先到。直线地块两侧均为 20 cm。
    for end in (-1, 1):
        for lane in (-1, 1):
            distances = np.sort(end * x[(end * x > 0) & (lane * y > 0)])
            gap = distances[0] - side / 2 - (platform[2] - cx)
            expected = 0.20 + (pitch / 2 if staggered and lane == end else 0.0)
            np.testing.assert_allclose(gap, expected, rtol=0, atol=1e-12)
            np.testing.assert_array_less(side, np.diff(distances))
