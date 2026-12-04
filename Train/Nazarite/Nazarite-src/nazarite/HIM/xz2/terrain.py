"""Competition obstacles used by the XZ2 HIM terrain curriculum."""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.terrains.terrain_generator import (
    SubTerrainCfg,
    TerrainGeometry,
    TerrainOutput,
)


def _floor(body, size: tuple[float, float]):
    return body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(size[0] / 2, size[1] / 2, 0.025),
        pos=(size[0] / 2, size[1] / 2, -0.025),
    )


_RAMP = (0.72, 0.52, 0.24, 1.0)
_FLOOR = (0.28, 0.28, 0.30, 1.0)


def _tire_ring(body, center, outer_diameter, inner_diameter, width, num_segments):
    """Local copy of the template's segmented, hollow collision tire."""
    if not 0.0 < inner_diameter < outer_diameter:
        raise ValueError("Tire diameters must satisfy 0 < inner < outer.")
    if width <= 0 or num_segments < 6:
        raise ValueError("Tire width must be positive and segments at least 6.")
    radius = (outer_diameter + inner_diameter) / 4
    radial_half = (outer_diameter - inner_diameter) / 4
    tangent_half = 2 * radius * math.sin(math.pi / num_segments) * 0.53
    geoms = []
    for index in range(num_segments):
        angle = 2 * math.pi * index / num_segments
        yaw = angle + math.pi / 2
        geom = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(tangent_half, radial_half, width / 2),
            pos=(
                center[0] + radius * math.cos(angle),
                center[1] + radius * math.sin(angle),
                center[2],
            ),
            quat=(math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)),
            friction=(0.8, 0.1, 0.1),
        )
        geoms.append(TerrainGeometry(geom=geom, color=(0.12, 0.12, 0.12, 1.0)))
    return geoms


def _interpolate(difficulty: float, bounds: tuple[float, float]) -> float:
    """Linearly interpolate ``bounds`` with a clamped difficulty in [0, 1]."""
    low, high = bounds
    return low + min(max(float(difficulty), 0.0), 1.0) * (high - low)


def _ramp_prism(
    spec: mujoco.MjSpec,
    body,
    x_points: tuple[float, float, float, float],
    y_bounds: tuple[float, float],
    height: float,
    rng: np.random.Generator,
) -> TerrainGeometry:
    """Create a closed ascent-deck-descent prism with solid collision volume.

    The eight vertices describe a convex trapezoid in the x-z plane, extruded
    along y. MuJoCo uses the convex hull for collision, so the collision volume
    is the same solid wedge the renderer draws; there is no hollow interior the
    legs could clip into.
    """
    x0, x1, x2, x3 = x_points
    y0, y1 = y_bounds
    vertices = np.asarray(
        (
            (x0, y0, 0.0),
            (x0, y1, 0.0),
            (x1, y0, height),
            (x1, y1, height),
            (x2, y0, height),
            (x2, y1, height),
            (x3, y0, 0.0),
            (x3, y1, 0.0),
        ),
        dtype=np.float64,
    )
    # Both end points meet the floor, so no zero-area vertical end faces.
    faces = (
        0,
        6,
        4,
        0,
        4,
        2,  # -y side
        1,
        3,
        5,
        1,
        5,
        7,  # +y side
        0,
        1,
        7,
        0,
        7,
        6,  # bottom
        0,
        2,
        3,
        0,
        3,
        1,  # ascent
        2,
        4,
        5,
        2,
        5,
        3,  # summit deck
        4,
        6,
        7,
        4,
        7,
        5,  # descent
    )
    mesh = spec.add_mesh(
        name=f"xz2_ramp_{rng.integers(int(1e9))}",
        uservert=vertices.ravel().tolist(),
        userface=list(faces),
    )
    geom = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=mesh.name,
    )
    geom.rgba = _RAMP
    return TerrainGeometry(geom=geom, color=_RAMP)


def _tire_mesh(
    spec: mujoco.MjSpec,
    name: str,
    outer_diameter: float,
    inner_diameter: float,
    tire_width: float,
) -> mujoco.MjsMesh:
    """Create a horizontal tire ring with the rule dimensions.

    The mesh is a rounded rectangular torus: 550 mm outside diameter and
    165 mm axial width, matching a 165/70R13 tire envelope.
    """
    outer_radius = outer_diameter / 2.0
    inner_radius = inner_diameter / 2.0
    if not 0.0 < inner_radius < outer_radius or tire_width <= 0.0:
        raise ValueError(
            "Tire dimensions must satisfy 0 < inner < outer and width > 0."
        )
    major_radius = (outer_radius + inner_radius) / 2.0
    radial_radius = (outer_radius - inner_radius) / 2.0
    axial_radius = tire_width / 2.0
    n_major, n_minor = 24, 8
    vertices: list[list[float]] = []
    for i in range(n_major):
        u = 2.0 * np.pi * i / n_major
        for j in range(n_minor):
            v = 2.0 * np.pi * j / n_minor
            radius = major_radius + radial_radius * np.cos(v)
            vertices.append(
                [radius * np.cos(u), radius * np.sin(u), axial_radius * np.sin(v)]
            )

    faces: list[int] = []
    for i in range(n_major):
        for j in range(n_minor):
            a = i * n_minor + j
            b = ((i + 1) % n_major) * n_minor + j
            c = ((i + 1) % n_major) * n_minor + (j + 1) % n_minor
            d = i * n_minor + (j + 1) % n_minor
            faces.extend((a, b, c, a, c, d))
    return spec.add_mesh(
        name=name,
        uservert=np.asarray(vertices, dtype=np.float64).ravel().tolist(),
        userface=faces,
    )


@dataclass(kw_only=True)
class BoxTireArrayTerrainCfg(SubTerrainCfg):
    """Dense rule-sized tire array after a clear launch platform."""

    tire_outer_diameter: float = 0.55
    tire_inner_diameter: float = 0.33
    tire_width: float = 0.165
    tire_pitch: float = 0.56
    tire_height: float = 0.165
    startup_zone_length: float = 4.0
    spawn_x_fraction: float = 0.25

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        del difficulty
        if not 0.0 <= self.startup_zone_length < self.size[0]:
            raise ValueError("startup_zone_length must be in [0, terrain length).")
        if self.tire_pitch <= 0.0:
            raise ValueError("tire_pitch must be positive.")
        body = spec.body("terrain")
        floor = _floor(body, self.size)
        mesh = _tire_mesh(
            spec,
            f"xz2_tire_ring_{rng.integers(int(1e9))}",
            self.tire_outer_diameter,
            self.tire_inner_diameter,
            self.tire_width,
        )
        geometries = [TerrainGeometry(geom=floor, color=(0.28, 0.28, 0.30, 1.0))]

        # Keep the first half of the patch clear for spawning, then fill the
        # remaining half with the rule-dimension tires at the configured pitch.
        tire_radius = self.tire_outer_diameter / 2.0
        x_min = self.startup_zone_length + tire_radius
        x_max = self.size[0] - tire_radius
        y_min = tire_radius
        y_max = self.size[1] - tire_radius

        def centered_lattice(lower: float, upper: float) -> np.ndarray:
            count = max(1, int(np.floor((upper - lower) / self.tire_pitch)) + 1)
            center = (lower + upper) / 2.0
            return center + (np.arange(count) - (count - 1) / 2.0) * self.tire_pitch

        tire_x = centered_lattice(x_min, x_max)
        tire_y = centered_lattice(y_min, y_max)
        for x in tire_x:
            for y in tire_y:
                geom = body.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_MESH,
                    meshname=mesh.name,
                    pos=(x, y, self.tire_height / 2),
                )
                geom.friction[:] = (0.8, 0.1, 0.1)
                geometries.append(
                    TerrainGeometry(geom=geom, color=(0.04, 0.04, 0.04, 1.0))
                )

        # Spawn in the center of the clear half; the tire field starts ahead.
        if not 0.0 <= self.spawn_x_fraction <= 1.0:
            raise ValueError("spawn_x_fraction must be in [0, 1].")
        origin = np.array([self.size[0] * self.spawn_x_fraction, self.size[1] / 2, 0.0])
        return TerrainOutput(origin=origin, geometries=geometries)


@dataclass(kw_only=True)
class BoxHighWallTerrainCfg(SubTerrainCfg):
    """A 300 mm high wall spanning the complete terrain width.

    The wall height is curriculum-scaled up to the 300 mm rule value. Its
    length is always the full patch width, so the policy cannot bypass it by
    walking around either end.
    """

    wall_height_range: tuple[float, float] = (0.05, 0.30)
    wall_thickness: float = 0.08
    spawn_x_fraction: float = 0.25

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        del rng
        body = spec.body("terrain")
        floor = _floor(body, self.size)
        height = self.wall_height_range[0] + difficulty * (
            self.wall_height_range[1] - self.wall_height_range[0]
        )
        wall = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            # Full width across y; only the x thickness is 80 mm.
            size=(self.wall_thickness / 2, self.size[1] / 2, height / 2),
            pos=(self.size[0] / 2, self.size[1] / 2, height / 2),
        )
        wall.friction[:] = (0.8, 0.1, 0.1)
        geometries = [
            TerrainGeometry(geom=floor, color=(0.28, 0.28, 0.30, 1.0)),
            TerrainGeometry(geom=wall, color=(0.20, 0.65, 0.30, 1.0)),
        ]
        if not 0.0 <= self.spawn_x_fraction <= 1.0:
            raise ValueError("spawn_x_fraction must be in [0, 1].")
        origin = np.array([self.size[0] * self.spawn_x_fraction, self.size[1] / 2, 0.0])
        return TerrainOutput(origin=origin, geometries=geometries)


@dataclass(kw_only=True)
class BoxTrapezoidRampTerrainCfg(SubTerrainCfg):
    """A solid trapezoidal ramp with optional curriculum-controlled width.

    The wedge rises from the floor, holds a flat summit deck and descends on
    the far side, so its x-z cross-section is a closed trapezoid. The ramp is
    full width in y by default to prevent bypassing; width_range creates a
    centered narrow variant. Both ascent and descent are graded by difficulty.
    """

    start_x: float = 1.6
    """Patch x of the first ramp vertex, in meters."""
    height_range: tuple[float, float] = (0.06, 0.36)
    """Summit height bound, interpolated by difficulty, in meters."""
    slope_angle_range: tuple[float, float] = (10.0, 20.0)
    """Ascent/descent angle bound, interpolated by difficulty, in degrees."""
    deck_length: float = 0.8
    """Summit deck length, in meters."""
    spawn_x_fraction: float = 0.075
    """Spawn origin x as a fraction of the patch width, leaving run-up room."""
    width_range: tuple[float, float] | None = None
    """Optional curriculum width; None retains the original full-width ramp."""

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        body = spec.body("terrain")
        floor = _floor(body, self.size)
        rise = _interpolate(difficulty, self.height_range)
        angle = math.radians(_interpolate(difficulty, self.slope_angle_range))
        run = rise / math.tan(angle)
        x0 = self.start_x
        x1 = x0 + run
        x2 = x1 + self.deck_length
        x3 = x2 + run
        if x3 > self.size[0] - 0.25:
            raise ValueError(
                f"A {rise:.2f} m ramp at {math.degrees(angle):.0f} deg needs "
                f"{x3 - x0:.2f} m, which does not fit in a {self.size[0]} m tile."
            )
        width = (
            self.size[1]
            if self.width_range is None
            else _interpolate(difficulty, self.width_range)
        )
        if not 0.0 < width <= self.size[1]:
            raise ValueError("Ramp width must be positive and fit the tile.")
        center_y = self.size[1] / 2
        prism = _ramp_prism(
            spec,
            body,
            (x0, x1, x2, x3),
            (center_y - width / 2, center_y + width / 2),
            rise,
            rng,
        )
        geometries = [
            TerrainGeometry(geom=floor, color=_FLOOR),
            prism,
        ]
        if not 0.0 <= self.spawn_x_fraction <= 1.0:
            raise ValueError("spawn_x_fraction must be in [0, 1].")
        origin = np.array([self.size[0] * self.spawn_x_fraction, self.size[1] / 2, 0.0])
        return TerrainOutput(origin=origin, geometries=geometries)


@dataclass(kw_only=True)
class BoxNarrowStairsTerrainCfg(SubTerrainCfg):
    """Straight ascent/deck/descent with the competition's 0.32 m treads.

    Three 0.12 m risers reach 0.36 m at maximum difficulty. Side ground stays
    at zero height, matching the arena rather than introducing artificial pits.
    """

    start_x: float = 1.6
    step_height_range: tuple[float, float] = (0.03, 0.12)
    step_depth: float = 0.32
    num_steps: int = 3
    deck_length: float = 0.8
    width_range: tuple[float, float] = (1.2, 0.8)
    spawn_x_fraction: float = 0.075

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        del rng
        width = _interpolate(difficulty, self.width_range)
        if self.num_steps < 1 or self.step_depth <= 0 or self.deck_length <= 0:
            raise ValueError("Stair step count, depth and deck must be positive.")
        if not 0 < width <= self.size[1]:
            raise ValueError("Stair width must be positive and fit the tile.")
        end_x = (
            self.start_x + 2 * (self.num_steps - 1) * self.step_depth + self.deck_length
        )
        if self.start_x < 0 or end_x > self.size[0] - 0.25:
            raise ValueError("Narrow staircase does not fit the tile.")
        if not 0 <= self.spawn_x_fraction <= 1:
            raise ValueError("spawn_x_fraction must be in [0, 1].")
        body = spec.body("terrain")
        geometries = [TerrainGeometry(geom=_floor(body, self.size), color=_FLOOR)]
        step_height = _interpolate(difficulty, self.step_height_range)
        if step_height <= 0:
            raise ValueError("Stair height must be positive.")

        def slab(x: float, length: float, height: float) -> None:
            geom = body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=(length / 2, width / 2, height / 2),
                pos=(x + length / 2, self.size[1] / 2, height / 2),
                friction=(0.8, 0.1, 0.1),
            )
            geometries.append(TerrainGeometry(geom=geom, color=_RAMP))

        for index in range(self.num_steps - 1):
            slab(
                self.start_x + index * self.step_depth,
                self.step_depth,
                (index + 1) * step_height,
            )
        deck_start = self.start_x + (self.num_steps - 1) * self.step_depth
        slab(deck_start, self.deck_length, self.num_steps * step_height)
        for index in range(self.num_steps - 1):
            slab(
                deck_start + self.deck_length + index * self.step_depth,
                self.step_depth,
                (self.num_steps - 1 - index) * step_height,
            )
        origin = np.array([self.size[0] * self.spawn_x_fraction, self.size[1] / 2, 0.0])
        return TerrainOutput(origin=origin, geometries=geometries)


__all__ = [
    "BoxHighWallTerrainCfg",
    "BoxNarrowStairsTerrainCfg",
    "BoxTireArrayTerrainCfg",
    "BoxTrapezoidRampTerrainCfg",
]
