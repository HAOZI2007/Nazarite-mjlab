"""Track physical traversal on the original tile before any environment resets."""

import math

import torch


class ObstacleTraversal:
    """Use the generated tile origins and actual supporting feet for each course."""

    def __init__(self, terrain_map, num_envs, device):
        cfg = terrain_map.cfg
        if (
            cfg.high_wall_crossing_clearance < 0
            or cfg.landing_hold_s <= 0
            or cfg.high_wall_hold_s <= 0
        ):
            raise ValueError("Invalid crossing clearance or landing hold time")
        tiles = terrain_map.generator.sub_terrains
        self.wall = terrain_map.family_names.index("high_wall")
        self.platform = terrain_map.family_names.index("high_platform")
        # Inverted pyramid: the historical stairs_down column starts at the bottom.
        self.climb = terrain_map.family_names.index("stairs_down")
        self.half_x, self.half_y = (v / 2 for v in terrain_map.size)
        wall = tiles["high_wall"]
        self.wall_edge = (
            terrain_map.size[0] * (0.5 - wall.spawn_x_fraction)
            + wall.wall_thickness / 2
        )
        self.wall_x = self.wall_edge + cfg.high_wall_crossing_clearance
        self.wall_hold_s = cfg.high_wall_hold_s
        deck = tiles["high_platform"]
        self.deck_center = terrain_map.size[0] * (0.5 - deck.spawn_x_fraction)
        self.deck_half = min(deck.platform_depth, terrain_map.size[0]) / 2
        low, high = deck.height_range
        self.deck_z = torch.linspace(low, high, terrain_map.rows, device=device)
        self.border = tiles["stairs_down"].border_width
        self.hold_s = cfg.landing_hold_s
        self.hold_steps = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.passed = torch.zeros_like(self.hold_steps, dtype=torch.bool)
        self.left_course = torch.zeros_like(self.passed)

    def reset(self, ids):
        self.hold_steps[ids] = 0
        self.passed[ids] = False
        self.left_course[ids] = False

    def advance(self, families, levels, origins, root, feet, contact, dt):
        """Latch a stable landing so walking off the far side does not erase it."""
        wall = families == self.wall
        platform = families == self.platform
        climb = families == self.climb
        x, y = (root[:, :2] - origins[:, :2]).unbind(-1)
        fx, fy, fz = (feet - origins[:, None, :]).unbind(-1)
        # Leaving the tile sideways before crossing cannot count as clearing it.
        self.left_course |= (y.abs() >= self.half_y) & ~self.passed
        crossed = wall & ~self.left_course & (x >= self.wall_x)

        on_deck = (x - self.deck_center).abs() < self.deck_half
        deck_feet = (
            ((fx - self.deck_center).abs() < self.deck_half)
            & (fy.abs() < self.half_y)
            & (fz >= self.deck_z[levels, None])
        )
        # The inverted pyramid's top border is at world z=0. Check both the
        # horizontal landing area and the rise from the actual bottom origin.
        edge_x, edge_y = self.half_x - self.border, self.half_y - self.border
        on_rim = (
            ((x.abs() >= edge_x) | (y.abs() >= edge_y))
            & (x.abs() < self.half_x)
            & (y.abs() < self.half_y)
        )
        rim_feet = (
            ((fx.abs() >= edge_x) | (fy.abs() >= edge_y))
            & (fx.abs() < self.half_x)
            & (fy.abs() < self.half_y)
            & (fz >= -origins[:, 2:3])
        )
        # XZ2 orders the sites and sensors FL, FR, RR, RL. Two front feet
        # propped against the lip alone must not qualify as a landing.
        support = contact & torch.where(platform[:, None], deck_feet, rim_feet)
        supported = support[:, :2].any(-1) & support[:, 2:].any(-1)
        landed = supported & (
            (platform & on_deck & ~self.left_course) | (climb & on_rim)
        )
        # A partial straddle may reach the root threshold before the hind feet clear.
        clear = crossed & (fx[:, 2:] > self.wall_edge).all(-1)
        self.hold_steps = torch.where(landed | clear, self.hold_steps + 1, 0)
        self.passed |= crossed | (
            landed & (self.hold_steps >= math.ceil(self.hold_s / dt))
        )
        return clear & (self.hold_steps >= math.ceil(self.wall_hold_s / dt))

    def successes(self, ids, families, relative_x, distance_ok):
        """Apply HIM's final root-x check on walls and stored landings elsewhere."""
        passed = self.passed[ids]
        wall = families == self.wall
        landing = (families == self.platform) | (families == self.climb)
        return torch.where(
            wall,
            passed & (relative_x >= self.wall_x),
            torch.where(landing, passed, distance_ok),
        )
