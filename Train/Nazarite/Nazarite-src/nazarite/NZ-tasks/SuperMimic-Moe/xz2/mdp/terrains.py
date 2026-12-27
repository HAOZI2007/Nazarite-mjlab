# Copyright (c) 2026-2027 zh
"""
内容：
    装配指定参考地形，从碰撞几何生成0.02米栅格并执行可微双线性查询。
    初始化几何查询使用MuJoCo高度场三角表面；运行时与来源一样在栅格域外夹取。
"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass, replace

import mujoco
import numpy as np
import torch

import mjlab.terrains as terrain_gen
from mjlab.terrains import TerrainEntityCfg, TerrainGeneratorCfg
from mjlab.terrains.terrain_generator import (
    SubTerrainCfg,
    TerrainOutput,
)
from mjlab.terrains.terrain_generator import (
    TerrainGeometry as MjTerrainGeometry,
)
from nazarite.HIM.xz2.terrain import BoxHighWallTerrainCfg, BoxTrapezoidRampTerrainCfg


@dataclass(kw_only=True)
class XZ2PyramidStairsTerrainCfg(terrain_gen.BoxPyramidStairsTerrainCfg):
    """Pyramid stairs whose tread width follows the terrain difficulty."""

    step_width_range: tuple[float, float] = (0.35, 0.25)

    def function(self, difficulty, spec, rng):
        step_width = self.step_width_range[0] + difficulty * (
            self.step_width_range[1] - self.step_width_range[0]
        )
        config = replace(self, step_width=step_width)
        return terrain_gen.BoxPyramidStairsTerrainCfg.function(
            config, difficulty, spec, rng
        )


@dataclass(kw_only=True)
class XZ2InvertedPyramidStairsTerrainCfg(
    terrain_gen.BoxInvertedPyramidStairsTerrainCfg
):
    """Inverted pyramid stairs with difficulty-dependent tread width."""

    step_width_range: tuple[float, float] = (0.35, 0.25)

    def function(self, difficulty, spec, rng):
        step_width = self.step_width_range[0] + difficulty * (
            self.step_width_range[1] - self.step_width_range[0]
        )
        config = replace(self, step_width=step_width)
        return terrain_gen.BoxInvertedPyramidStairsTerrainCfg.function(
            config, difficulty, spec, rng
        )


@dataclass(kw_only=True)
class XZ2TransversePlatformTerrainCfg(SubTerrainCfg):
    """Raised platform spanning the tile, with a spawn area before it."""

    height_range: tuple[float, float] = (0.20, 0.50)
    platform_depth: float = 2.5
    spawn_x_fraction: float = 0.10

    def function(self, difficulty, spec, rng):
        del rng
        body = spec.body("terrain")
        floor = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(self.size[0] / 2, self.size[1] / 2, 0.025),
            pos=(self.size[0] / 2, self.size[1] / 2, -0.025),
        )
        height = self.height_range[0] + difficulty * (
            self.height_range[1] - self.height_range[0]
        )
        depth = min(self.platform_depth, self.size[0])
        platform = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(depth / 2, self.size[1] / 2, height / 2),
            pos=(self.size[0] / 2, self.size[1] / 2, height / 2),
        )
        origin = np.asarray(
            (self.size[0] * self.spawn_x_fraction, self.size[1] / 2, 0.0)
        )
        return TerrainOutput(
            origin=origin,
            geometries=[
                MjTerrainGeometry(geom=floor),
                MjTerrainGeometry(geom=platform),
            ],
        )


def reference_generator(cfg) -> TerrainGeneratorCfg:
    """Retain the Ri-5036 grid and course while using the requested XZ2 terrains."""
    size = tuple(cfg.patch_size_m)
    stair_border = (size[0] - 2.5 - 2 * 5 * 0.35) / 2
    generator = TerrainGeneratorCfg(
        seed=cfg.seed,
        size=size,
        num_rows=cfg.core_rows,
        num_cols=cfg.num_cols,
        border_width=cfg.outer_flat_width_m,
        curriculum=True,
        difficulty_range=(0.0, 1.0),
        sub_terrains={
            "flat": terrain_gen.BoxFlatTerrainCfg(proportion=0.10),
            # Use the same solid trapezoid ramp as XZ2-HIM.  The historical
            # family names are kept so saved curriculum and tensorboard keys
            # remain readable.
            "slope_up": BoxTrapezoidRampTerrainCfg(
                proportion=0.10,
                start_x=cfg.slope_start_x,
                height_range=tuple(cfg.slope_height_range),
                slope_angle_range=tuple(cfg.slope_angle_range),
                deck_length=cfg.slope_deck_length,
                spawn_x_fraction=0.075,
            ),
            "slope_down": BoxTrapezoidRampTerrainCfg(
                proportion=0.10,
                start_x=cfg.slope_start_x,
                height_range=tuple(cfg.slope_height_range),
                slope_angle_range=tuple(cfg.slope_angle_range),
                deck_length=cfg.slope_deck_length,
                spawn_x_fraction=0.075,
            ),
            "stairs_up": XZ2PyramidStairsTerrainCfg(
                proportion=0.15,
                step_height_range=(0.03, 0.20),
                step_width=0.35,
                step_width_range=tuple(cfg.stairs_step_width_range),
                platform_width=2.5,
                border_width=stair_border,
            ),
            "stairs_down": XZ2InvertedPyramidStairsTerrainCfg(
                proportion=0.15,
                step_height_range=(0.03, 0.20),
                step_width=0.35,
                step_width_range=tuple(cfg.stairs_step_width_range),
                platform_width=2.5,
                border_width=stair_border,
            ),
            "random_grid": terrain_gen.BoxRandomGridTerrainCfg(
                proportion=0.15,
                grid_width=0.4,
                grid_height_range=(0.0, 0.10),
                platform_width=1.0,
                border_width=0.25,
                fill_gaps=True,
                merge_similar_heights=True,
                height_merge_threshold=0.05,
                max_merge_distance=3,
            ),
            "high_wall": BoxHighWallTerrainCfg(
                proportion=cfg.high_wall_base_probability,
                wall_height_range=(0.05, 0.30),
                wall_thickness=0.08,
            ),
            "high_platform": XZ2TransversePlatformTerrainCfg(
                proportion=0.15,
                height_range=(0.20, 0.50),
                platform_depth=2.5,
            ),
        },
    )

    # Preserve relative weights among all seven non-wall families.
    others = [
        tile for name, tile in generator.sub_terrains.items() if name != "high_wall"
    ]
    total = sum(tile.proportion for tile in others)
    if not 0 < cfg.high_wall_base_probability < 1:
        raise ValueError("high_wall_base_probability must be between zero and one")
    for tile in others:
        tile.proportion *= (1 - cfg.high_wall_base_probability) / total
    return generator


def clean_look(terrain):
    """保留参考地面的材质、背景与补光。"""
    from mjlab.utils.spec_config import LightCfg, MaterialCfg, TextureCfg

    terrain.textures = (
        TextureCfg(
            name="sky",
            type="skybox",
            builtin="gradient",
            rgb1=(0.93, 0.95, 0.98),
            rgb2=(0.62, 0.74, 0.87),
            width=512,
            height=3072,
        ),
        TextureCfg(
            name="grid",
            type="2d",
            builtin="checker",
            mark="edge",
            rgb1=(0.66, 0.66, 0.65),
            rgb2=(0.62, 0.62, 0.61),
            markrgb=(0.46, 0.47, 0.50),
            width=512,
            height=512,
        ),
    )
    terrain.materials = (
        MaterialCfg(
            name="ground",
            texture="grid",
            texuniform=True,
            texrepeat=(1.0, 1.0),
            reflectance=0.0,
            geom_names_expr=(".*",),
        ),
    )
    terrain.lights = (
        LightCfg(
            name="fill",
            type="directional",
            pos=(0.0, 0.0, 10.0),
            dir=(0.3, 0.2, -1.0),
            diffuse=(0.12, 0.12, 0.12),
            specular=(0.0, 0.0, 0.0),
            ambient=(0.12, 0.13, 0.15),
            castshadow=False,
        ),
    )
    return terrain


class TerrainMap:
    """Each terrain family occupies a column across the configured difficulty rows."""

    def __init__(self, cfg):
        self.cfg = deepcopy(cfg)
        self.plane = cfg.mode == "flat"
        self.size = tuple(cfg.patch_size_m)
        self.generator = None if self.plane else reference_generator(cfg)
        self.family_names = (
            ("flat",) if self.plane else tuple(self.generator.sub_terrains)
        )
        weights = (
            (1.0,)
            if self.plane
            else tuple(term.proportion for term in self.generator.sub_terrains.values())
        )
        total_weight = sum(weights)
        self.proportions = tuple(weight / total_weight for weight in weights)
        self.rows, self.cols = (
            (1, 1) if self.plane else (self.generator.num_rows, len(self.family_names))
        )
        self.level_counts = (self.rows,) * self.cols
        self.row_offset = self.rings = 0
        self.support_half_extent = (
            np.asarray((self.rows, self.cols)) * self.size / 2 + cfg.outer_flat_width_m
        )
        self.origins = None

    def entity_cfg(self):
        if self.plane:
            return clean_look(TerrainEntityCfg(terrain_type="plane"))
        return clean_look(
            TerrainEntityCfg(
                terrain_type="generator",
                terrain_generator=deepcopy(self.generator),
                max_init_terrain_level=min(self.cfg.max_init_level, self.rows - 1),
            )
        )

    def bind(self, origins):
        if self.plane:
            return
        self.origins = origins.detach().clone()

    def spawn_origins(self, family_ids, levels):
        return self.origins[levels, family_ids].clone()


class PlaneSurface:
    """无界平面，前向保留数值为零的位置导数。"""

    def __init__(self, device="cpu", height=0.0):
        self.device = torch.device(device)
        self.elevation = float(height)

    def height_unchecked(self, xy):
        """保留输入的零梯度，供真实采集与编译想象使用。"""
        return xy.sum(-1) * 0 + self.elevation


class TerrainGeometry:
    """从静态碰撞表面生成任务共用的高度栅格。"""

    @classmethod
    def from_model(cls, model, device="cpu", terrain_map=None):
        if terrain_map.plane:
            return PlaneSurface(device)
        self = cls()
        self.device = torch.device(device)
        self.rows, self.cols = terrain_map.rows, terrain_map.cols
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        terrain_ids = []
        for geom in range(model.ngeom):
            body = model.body(model.geom_bodyid[geom]).name
            if body == "terrain" or body.endswith("/terrain"):
                terrain_ids.append(geom)
        if not terrain_ids:
            raise ValueError("Compiled model has no terrain collision geometry")
        bucket_count = self.rows * self.cols + 1
        boxes = [[] for _ in range(bucket_count)]
        meshes = [[] for _ in range(bucket_count)]
        fields = [None] * bucket_count
        digest = hashlib.sha256()
        digest.update(
            json.dumps(
                {
                    "rows": self.rows,
                    "cols": self.cols,
                    "size": terrain_map.size,
                    "support": terrain_map.support_half_extent.tolist(),
                },
                sort_keys=True,
            ).encode()
        )
        half = np.asarray((self.rows, self.cols)) * terrain_map.size / 2
        for geom in terrain_ids:
            kind = model.geom_type[geom]
            position = data.geom_xpos[geom].copy()
            matrix = data.geom_xmat[geom].reshape(3, 3)
            if kind != mujoco.mjtGeom.mjGEOM_MESH and not np.allclose(
                matrix, np.eye(3), atol=1e-6
            ):
                raise ValueError(
                    "Static terrain query only supports axis-aligned boxes, "
                    "heightfields, and terrain meshes"
                )
            dimensions = model.geom_size[geom].copy()
            digest.update(np.asarray([kind], dtype=np.int64).tobytes())
            digest.update(position.tobytes())
            digest.update(dimensions.tobytes())
            if kind == mujoco.mjtGeom.mjGEOM_BOX:
                lower, upper = (
                    position[:2] - dimensions[:2],
                    position[:2] + dimensions[:2],
                )
                first = np.floor((lower + half + 1e-8) / terrain_map.size).astype(int)
                last = np.floor((upper + half - 1e-8) / terrain_map.size).astype(int)
                value = (*position[:2], *dimensions[:2], position[2] + dimensions[2])
                for row in range(max(0, first[0]), min(self.rows - 1, last[0]) + 1):
                    for col in range(max(0, first[1]), min(self.cols - 1, last[1]) + 1):
                        boxes[row * self.cols + col].append(value)
                if (lower < -half).any() or (upper > half).any():
                    boxes[-1].append(value)
            elif kind == mujoco.mjtGeom.mjGEOM_HFIELD:
                field_id = model.geom_dataid[geom]
                nrow, ncol = (
                    int(model.hfield_nrow[field_id]),
                    int(model.hfield_ncol[field_id]),
                )
                address = model.hfield_adr[field_id]
                heights = model.hfield_data[address : address + nrow * ncol].copy()
                field_size = model.hfield_size[field_id].copy()
                digest.update(field_size.tobytes())
                digest.update(heights.tobytes())
                cell = np.floor((position[:2] + half) / terrain_map.size).astype(int)
                if ((cell < 0) | (cell >= (self.rows, self.cols))).any():
                    raise ValueError("Heightfield centre lies outside the terrain map")
                bucket = cell[0] * self.cols + cell[1]
                if fields[bucket] is not None:
                    raise ValueError(
                        "Each terrain tile must contain at most one heightfield"
                    )
                fields[bucket] = (position, field_size, nrow, ncol, heights)
            elif kind == mujoco.mjtGeom.mjGEOM_MESH:
                mesh_id = model.geom_dataid[geom]
                vertex_start = model.mesh_vertadr[mesh_id]
                vertex_count = model.mesh_vertnum[mesh_id]
                face_start = model.mesh_faceadr[mesh_id]
                face_count = model.mesh_facenum[mesh_id]
                vertices = model.mesh_vert[
                    vertex_start : vertex_start + vertex_count
                ].copy()
                vertices = vertices @ matrix.T + position
                faces = model.mesh_face[face_start : face_start + face_count].copy()
                lower, upper = vertices[:, :2].min(0), vertices[:, :2].max(0)
                first = np.floor((lower + half + 1e-8) / terrain_map.size).astype(int)
                last = np.floor((upper + half - 1e-8) / terrain_map.size).astype(int)
                for row in range(max(0, first[0]), min(self.rows - 1, last[0]) + 1):
                    for col in range(max(0, first[1]), min(self.cols - 1, last[1]) + 1):
                        meshes[row * self.cols + col].append((vertices, faces))
                if (lower < -half).any() or (upper > half).any():
                    meshes[-1].append((vertices, faces))
                digest.update(vertices.tobytes())
                digest.update(faces.tobytes())
            else:
                raise ValueError(f"Unsupported terrain collision geometry: {kind}")
        self.geometry_hash = digest.hexdigest()
        max_boxes = max(max(map(len, boxes)), 1)
        box_data = np.zeros((bucket_count, max_boxes, 5), dtype=np.float64)
        box_data[..., 2:4] = -1
        box_data[..., 4] = -np.inf
        for bucket, values in enumerate(boxes):
            if values:
                box_data[bucket, : len(values)] = values
        self.boxes = torch.from_numpy(box_data).to(device)
        self.meshes = [
            [
                (
                    torch.from_numpy(vertices).to(device=device, dtype=torch.float64),
                    torch.from_numpy(faces).to(device=device, dtype=torch.long),
                )
                for vertices, faces in values
            ]
            for values in meshes
        ]
        max_samples = max(
            [entry[2] * entry[3] for entry in fields if entry is not None] + [4]
        )
        field_values = np.zeros((bucket_count, max_samples), dtype=np.float64)
        field_info = np.zeros((bucket_count, 7), dtype=np.float64)
        field_info[:, 2:4] = 1
        field_rows = np.full((bucket_count, 2), 2, dtype=np.int64)
        field_present = np.zeros(bucket_count, dtype=bool)
        for bucket, entry in enumerate(fields):
            if entry is None:
                continue
            position, sizes, nrow, ncol, heights = entry
            field_values[bucket, : len(heights)] = heights
            field_info[bucket] = (*position[:2], *sizes[:2], position[2], sizes[2], 1)
            field_rows[bucket] = nrow, ncol
            field_present[bucket] = True
        self.field_values = torch.from_numpy(field_values).to(device)
        self.field_info = torch.from_numpy(field_info).to(device)
        self.field_shapes = torch.from_numpy(field_rows).to(device)
        self.field_present = torch.from_numpy(field_present).to(device)
        return self

    def rasterize(self, xs, ys):
        """按轴对齐碰撞几何填充来源射线栅格，不逐点广播全部箱体。"""
        heights = torch.full((ys.numel(), xs.numel()), -torch.inf, dtype=torch.float64)
        # 同一箱体可同时登记在相邻地块，仅在初始化去重一次。
        boxes = torch.unique(self.boxes.reshape(-1, 5), dim=0)
        boxes = boxes[boxes[:, 2] >= 0]
        for box in boxes:
            cx, cy, hx, hy, top = box.tolist()
            x0 = int(torch.searchsorted(xs, torch.tensor(cx - hx, dtype=xs.dtype)))
            x1 = int(
                torch.searchsorted(
                    xs, torch.tensor(cx + hx, dtype=xs.dtype), right=True
                )
            )
            y0 = int(torch.searchsorted(ys, torch.tensor(cy - hy, dtype=ys.dtype)))
            y1 = int(
                torch.searchsorted(
                    ys, torch.tensor(cy + hy, dtype=ys.dtype), right=True
                )
            )
            region = heights[y0:y1, x0:x1]
            region.copy_(torch.maximum(region, region.new_tensor(top)))
        for bucket in self.field_present.nonzero().flatten().tolist():
            info = self.field_info[bucket]
            x0, y0 = (
                int(torch.searchsorted(axis, info[dim] - info[dim + 2]))
                for dim, axis in enumerate((xs, ys))
            )
            x1, y1 = (
                int(torch.searchsorted(axis, info[dim] + info[dim + 2], right=True))
                for dim, axis in enumerate((xs, ys))
            )
            gx, gy = torch.meshgrid(xs[x0:x1], ys[y0:y1], indexing="xy")
            points = torch.stack((gx.flatten(), gy.flatten()), -1)
            # 此处查询同样使用三角插值，对应MuJoCo高度场碰撞的表面。
            values = torch.cat(
                [self._field_heights(chunk, bucket) for chunk in points.split(65536)]
            )
            region = heights[y0:y1, x0:x1]
            region.copy_(torch.maximum(region, values.reshape(region.shape)))
        for values in self.meshes:
            for vertices, faces in values:
                lower, upper = vertices[:, :2].amin(0), vertices[:, :2].amax(0)
                x0 = int(torch.searchsorted(xs, lower[0]))
                x1 = int(torch.searchsorted(xs, upper[0], right=True))
                y0 = int(torch.searchsorted(ys, lower[1]))
                y1 = int(torch.searchsorted(ys, upper[1], right=True))
                if x0 >= x1 or y0 >= y1:
                    continue
                gx, gy = torch.meshgrid(xs[x0:x1], ys[y0:y1], indexing="xy")
                region = heights[y0:y1, x0:x1]
                for face in faces:
                    triangle = vertices[face]
                    x_a, y_a, z_a = triangle[0]
                    x_b, y_b, z_b = triangle[1]
                    x_c, y_c, z_c = triangle[2]
                    denominator = (y_b - y_c) * (x_a - x_c) + (
                        x_c - x_b
                    ) * (y_a - y_c)
                    if torch.abs(denominator) < 1e-12:
                        continue
                    weight_a = (
                        (y_b - y_c) * (gx - x_c)
                        + (x_c - x_b) * (gy - y_c)
                    ) / denominator
                    weight_b = (
                        (y_c - y_a) * (gx - x_c)
                        + (x_a - x_c) * (gy - y_c)
                    ) / denominator
                    weight_c = 1.0 - weight_a - weight_b
                    inside = (weight_a >= 0) & (weight_b >= 0) & (weight_c >= 0)
                    surface = weight_a * z_a + weight_b * z_b + weight_c * z_c
                    region.copy_(
                        torch.where(inside, torch.maximum(region, surface), region)
                    )
        return torch.where(torch.isfinite(heights), heights, 0).float()

    def _field_heights(self, points, bucket):
        info, sizes = self.field_info[bucket], self.field_shapes[bucket]
        uv = ((points - info[:2] + info[2:4]) / (2 * info[2:4])).clamp(0, 1)
        coordinate = uv * (sizes.flip(-1) - 1)
        index = torch.minimum(coordinate.floor().long(), sizes.flip(-1) - 2)
        fx, fy = (coordinate - index).unbind(-1)
        c, r = index.unbind(-1)
        width = sizes[1]
        z00, z01 = (
            self.field_values[bucket, r * width + c],
            self.field_values[bucket, r * width + c + 1],
        )
        z10, z11 = (
            self.field_values[bucket, (r + 1) * width + c],
            self.field_values[bucket, (r + 1) * width + c + 1],
        )
        value = torch.where(
            fx >= fy,
            z00 + fx * (z01 - z00) + fy * (z11 - z01),
            z00 + fx * (z11 - z10) + fy * (z10 - z00),
        )
        return info[4] + info[5] * value


class TerrainSurface:
    """参考0.02米高度栅格：双线性插值及域外clamp，与来源采样同义。"""

    @classmethod
    def from_model(cls, model, device="cpu", terrain_map=None):
        if terrain_map.plane:
            return PlaneSurface(device)
        self = cls()
        self.device = torch.device(device)
        cfg = terrain_map.cfg
        origins = terrain_map.origins.reshape(-1, 3).cpu().numpy()
        self.origin = (
            float(origins[:, 0].min() - cfg.field_half_m),
            float(origins[:, 1].min() - cfg.field_half_m),
        )
        upper = (
            float(origins[:, 0].max() + cfg.field_half_m),
            float(origins[:, 1].max() + cfg.field_half_m),
        )
        self.res = cfg.field_resolution_m
        geometry = TerrainGeometry.from_model(model, terrain_map=terrain_map)
        payload = f"reference_heightfield_v1/{geometry.geometry_hash}/{self.origin}/{upper}/{self.res}"
        self.geometry_hash = hashlib.sha256(payload.encode()).hexdigest()
        from pathlib import Path

        path = (
            Path(cfg.field_cache_dir)
            / f"heightfield_blind_{self.geometry_hash[:12]}.pt"
        )
        if path.exists():
            self.h = torch.load(path, map_location=self.device, weights_only=True)["h"]
            return self
        xs = torch.from_numpy(np.arange(self.origin[0], upper[0] + 1e-9, self.res))
        ys = torch.from_numpy(np.arange(self.origin[1], upper[1] + 1e-9, self.res))
        heights = geometry.rasterize(xs, ys)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"h": heights, "origin": self.origin, "res": self.res}, path)
        self.h = heights.to(self.device)
        return self

    def height_unchecked(self, xy):
        gx = (xy[..., 0] - self.origin[0]) / self.res
        gy = (xy[..., 1] - self.origin[1]) / self.res
        height, width = self.h.shape
        gx, gy = gx.clamp(0, width - 1.001), gy.clamp(0, height - 1.001)
        x0, y0 = gx.floor().long(), gy.floor().long()
        fx, fy = gx - x0, gy - y0
        h00, h01 = self.h[y0, x0], self.h[y0, x0 + 1]
        h10, h11 = self.h[y0 + 1, x0], self.h[y0 + 1, x0 + 1]
        return (h00 * (1 - fx) + h01 * fx) * (1 - fy) + (h10 * (1 - fx) + h11 * fx) * fy
