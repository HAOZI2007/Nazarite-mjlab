# Copyright (c) 2026-2027 zh
# Copyright (c) 2026 ETH Zurich
"""内容：按 XZ2 尺度生成与中央平台等宽的深底直线或交错方桩带。

来源：terrain-grounded-imagination@a64911f，env/terrains.py；MIT许可见LICENSE_TGI。
"""

import numpy as np
import trimesh


def mesh_stepping_stones_terrain(difficulty, cfg):
    """纵向平台按名义节距取整并同奇偶居中，左右各一列桩，出生点对准列间中线。"""
    level = int(np.floor(difficulty * cfg.num_levels))
    tile_seed = (
        cfg.seed * 6364136223846793005 + cfg.column * 1000003 + level * 10007
    ) % 2**32
    rng = np.random.default_rng(np.random.RandomState(tile_seed).randint(2**31))
    floor = -rng.uniform(*cfg.floor_depth_range)
    u = level / (cfg.num_levels - 1)
    side, gap_x, gap_y, shift, height = [
        low + u * (high - low)
        for low, high in (
            cfg.stone_size_range,
            cfg.gap_x_range,
            cfg.gap_y_range,
            cfg.shift_range,
            cfg.height_range,
        )
    ]
    count_x = round(cfg.size[0] / (side + gap_x))
    platform_cells = round(cfg.platform_width / (side + gap_x))
    platform_cells += (count_x - platform_cells) % 2
    pitch_x = cfg.size[0] / count_x
    scale = pitch_x / (side + gap_x)
    side, gap_y, shift = side * scale, gap_y * scale, shift * scale
    pitch_y = side + gap_y
    # 交错时左右列各偏移四分之一节距，按较近的首桩确定平台边缘。
    lane_offset = pitch_x / 4 if cfg.staggered else 0.0
    first_distance = (platform_cells + 1) * pitch_x / 2 - lane_offset
    half_x, half_y = first_distance - side / 2 - cfg.platform_gap, side + gap_y / 2
    first = (count_x - platform_cells) // 2
    last = first + platform_cells - 1
    cx, cy = np.asarray(cfg.size) / 2
    rectangles = [
        (cx - half_x, cx + half_x, cy - half_y, cy + half_y, floor, 0.0),
        (0.0, cfg.size[0], 0.0, cfg.size[1], floor - 0.1, floor),
    ]
    for i in range(count_x):
        if first <= i <= last:
            continue
        # 首排保留列间错位，取消随机位移，采样顺序不变。
        jitter = 0.0 if i in (first - 1, last + 1) else shift
        for direction in (-1, 1):
            x = (
                (i + 0.5) * pitch_x
                + rng.uniform(-jitter, jitter)
                + direction * lane_offset
            )
            y = cy + direction * pitch_y / 2
            top = rng.uniform(-height, height)
            # 交错后只保留地块边界内的完整方桩。
            if cfg.staggered and not (side / 2 <= x <= cfg.size[0] - side / 2):
                continue
            rectangles.append(
                (x - side / 2, x + side / 2, y - side / 2, y + side / 2, floor, top)
            )
    meshes = [
        trimesh.creation.box(
            (x1 - x0, y1 - y0, z1 - z0),
            trimesh.transformations.translation_matrix(
                ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)
            ),
        )
        for x0, x1, y0, y1, z0, z1 in rectangles
    ]
    return meshes, np.array([cx, cy, 0.0])
