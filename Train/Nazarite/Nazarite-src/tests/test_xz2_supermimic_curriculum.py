"""Regression tests for the XZ2 Rough curriculum and directed commands."""

from importlib import import_module
from types import SimpleNamespace

import pytest
import torch

ROOT = "nazarite.NZ-tasks.SuperMimic-Moe.xz2"
config = import_module(f"{ROOT}.config.xz2_supermimic_config")
env_cfg = import_module(f"{ROOT}.xz2_supermimic_env_cfg")
commands = import_module(f"{ROOT}.mdp.commands")
spec = import_module(f"{ROOT}.mdp.state_spec")
curriculums = import_module(f"{ROOT}.mdp.curriculums")
terrains = import_module(f"{ROOT}.mdp.terrains")


@pytest.fixture
def terrain():
    cfg = config.XZ2SuperMimicCfg().terrain
    cfg.mode = "rough"
    return terrains.TerrainMap(cfg)


def course(terrain, *names):
    # Scenario tests specify level zero, independently of the training defaults.
    terrain.cfg.high_wall_max_init_level = 0
    # These scenarios explicitly choose the family of every row.
    terrain.cfg.flat_min_fraction = 0.0
    count = len(names)
    c = curriculums.TerrainCurriculum(terrain, count, max_init_level=0)
    ids = torch.arange(count)
    c.set_initial_families(torch.tensor([terrain.family_names.index(n) for n in names]))
    c.reset(ids, torch.zeros(count, 2))
    return c


def test_initial_rows_and_disabled_curriculum(terrain):
    assert terrain.rows == 10 and terrain.cols == 8
    assert terrain.entity_cfg().max_init_terrain_level == 1
    assert terrain.cfg.slope_angle_range == (10.0, 40.0)
    c = curriculums.TerrainCurriculum(terrain, 32, terrain.cfg.max_init_level)
    assert c.bank[:, torch.arange(terrain.cols) != c.wall, 0].max() <= 1
    assert c.bank[:, c.wall, 0].max() <= 3
    assert c.base_probabilities[c.wall].item() == pytest.approx(0.15)
    assert c.sampling_probabilities().sum().item() == pytest.approx(1.0)
    assert not c.bank[:, terrain.family_names.index("flat")].any()
    disabled = curriculums.TerrainCurriculum(terrain, 3, enabled=False)
    levels = disabled.levels.clone()
    disabled.set_initial_families(torch.tensor([1, 2, 3]))
    assert torch.equal(levels, disabled.levels)
    plane = terrains.TerrainMap(config.XZ2SuperMimicCfg().terrain)
    assert not curriculums.TerrainCurriculum(plane, 3).enabled


def test_spawn_mask_heading_and_manual_override(terrain, monkeypatch):
    cfg = config.XZ2SuperMimicCfg().commands
    assert cfg.uphill_forward_fraction == 0.7
    c = course(terrain, "high_wall", "high_platform", "stairs_down", "stairs_up")
    tile = SimpleNamespace(cfg=terrain.entity_cfg(), terrain_types=c.family_ids)
    env = SimpleNamespace(num_envs=4, device="cpu", scene=SimpleNamespace(terrain=tile))
    yaw_ranges = {}

    def record(env, ids, pose, velocity):
        for i in ids.tolist():
            yaw_ranges[i] = pose["yaw"]

    monkeypatch.setattr(env_cfg.envs_mdp, "reset_root_state_uniform", record)
    pose = {"yaw": (-3.14, 3.14)}
    env_cfg.reset_rough_root(env, None, pose, {}, 1.0)
    assert env._xz2_directed_course.tolist() == [True, True, True, False]
    assert yaw_ranges == {0: (0, 0), 1: (0, 0), 2: (0, 0), 3: pose["yaw"]}
    env_cfg.reset_rough_root(env, torch.tensor([2]), pose, {}, 0.0)
    assert env._xz2_directed_course.tolist() == [True, True, False, False]
    assert yaw_ranges[2] == pose["yaw"]

    cfg.rel_standing_envs = 1.0
    state = SimpleNamespace(
        memory=torch.zeros(4, spec.MEMORY_DIM),
        command=torch.zeros(4, 3),
        context=torch.zeros(4, spec.CONTEXT_DIM),
    )
    state.context[:, spec.CONTEXT_FORWARD_ONLY_TERRAIN] = env._xz2_directed_course
    state.context[:, spec.CONTEXT_RANGES] = torch.tensor(cfg.initial_ranges).flatten()
    state.command[1, 0] = -0.6
    state.memory[1, spec.COMMAND_OVERRIDE] = 1
    physical = torch.zeros(4, 73)
    physical[:, 72] = 0.4
    for _ in range(4):
        cmd, _, heading, standing, _ = commands.advance_commands(
            cfg, state, physical, 0.02
        )
        assert 0.3 <= cmd[0, 0] <= 1.0
        assert cmd[0, 1] == 0 and cmd[0, 2].item() == pytest.approx(-0.2)
        assert not heading[:2].any() and not standing[:2].any()
        assert torch.equal(cmd[1:], state.command[1:])


def test_flat_command_distribution_and_unchanged_rough_draws():
    cfg = config.XZ2SuperMimicCfg().commands
    count = 40_000
    context = torch.zeros(count, spec.CONTEXT_DIM)
    context[:, spec.CONTEXT_RANGES] = torch.tensor(cfg.initial_ranges).flatten()
    context[:, spec.CONTEXT_FLAT_TERRAIN] = 1
    yaw = torch.zeros(count)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(72)
        cmd, timer, heading, standing, forward = commands.sample_commands(
            cfg, context, yaw
        )
        cmd = commands.heading_command(cfg, cmd, yaw, heading, standing, forward)
        slow = forward & (cmd[:, 0] < 0.30)
        normal = forward & ~slow
        other = ~(standing | forward)
        assert not (standing & forward).any()
        assert not cmd[standing].any() and not cmd[forward, 1:].any()
        assert timer.min() >= 4 and timer.max() <= 12
        assert cmd[slow, 0].min() >= 0.11 and cmd[normal, 0].max() <= 1
        for mask, target in zip(
            (standing, slow, normal, other), (0.15, 0.25, 0.25, 0.35), strict=True
        ):
            assert mask.float().mean().item() == pytest.approx(target, abs=0.01)
        # Same seed must reproduce every legacy sample off flat ground.
        context[:, spec.CONTEXT_FLAT_TERRAIN] = 0
        context[::2, spec.CONTEXT_FORWARD_ONLY_TERRAIN] = 1
        torch.manual_seed(72)
        current = commands.sample_commands(cfg, context, yaw)
        torch.manual_seed(72)
        old = commands.sample_commands(cfg, context, yaw, flat_walk_enabled=False)
        for a, b in zip(current, old, strict=True):
            assert torch.equal(a, b)


def test_wall_requires_far_side_and_rejects_detours(terrain):
    c = course(terrain, *(["high_wall"] * 5))
    t = c.traversal
    assert t.wall_x == pytest.approx(2.44)
    origins = torch.zeros(5, 3)
    root = origins.clone()
    feet = torch.zeros(5, 4, 3)
    contact = torch.ones(5, 4, dtype=torch.bool)

    def advance():
        t.advance(c.family_ids, c.levels, origins, root, feet, contact, 0.02)

    root[3, 1] = 4.1
    advance()
    root[:, 1] = 0
    root[:, 0] = torch.tensor([2.44, 2.43, -4.0, 3.0, 3.0])
    advance()
    root[4, 0] = 1.5
    ok = t.successes(torch.arange(5), c.family_ids, root[:, 0], contact[:, 0])
    assert ok.tolist() == [True, False, False, False, False]
    t.reset(torch.tensor([0, 3]))
    assert not t.passed[0] and not t.left_course[3] and t.passed[4]


class Scene(dict):
    env_origins: torch.Tensor


def make_env(count):
    data = SimpleNamespace(
        root_link_pos_w=torch.zeros(count, 3), site_pos_w=torch.zeros(count, 4, 3)
    )
    contact = SimpleNamespace(
        found=torch.ones(count, 4), force=torch.ones(count, 4, 3) * 15
    )
    scene = Scene(
        robot=SimpleNamespace(data=data),
        feet_ground_contact=SimpleNamespace(data=contact),
    )
    scene.env_origins = torch.zeros(count, 3)
    return SimpleNamespace(
        scene=scene,
        common_step_counter=1,
        episode_length_buf=torch.ones(count),
        max_episode_length_s=20,
        step_dt=0.02,
    )


@pytest.mark.parametrize("family", ["high_platform", "stairs_down"])
def test_landing_requires_support_and_survival(terrain, family):
    c = course(terrain, *([family] * 6))
    ids = torch.arange(6)
    env = make_env(6)
    data = env.scene["robot"].data
    contact = env.scene["feet_ground_contact"].data
    command = torch.tensor([[0.6, 0.0, 0.0]]).repeat(6, 1)
    if family == "stairs_down":
        env.scene.env_origins[:, 2] = -0.18
    top = 0.20 if family == "high_platform" else 0.0
    data.root_link_pos_w[:, 0] = 3.4
    data.site_pos_w[:, :, 0] = 3.4
    data.site_pos_w[:, :, 2] = top + 0.02
    contact.found[1, 2:] = 0  # front feet alone
    contact.force[2, :, 2] = 0  # no vertical support
    data.site_pos_w[3, :, 2] = top - 0.05
    data.site_pos_w[4, :, 0] = 1.5
    contact.found[0, 1] = contact.found[0, 3] = 0  # diagonal support
    for _ in range(9):
        c.advance(env, command, torch.arange(4))
    assert not c.traversal.passed.any()
    c.advance(env, command, torch.arange(4))
    assert c.traversal.passed.tolist() == [True, False, False, False, False, True]
    data.root_link_pos_w[:, 0] = 5.0
    contact.found.zero_()
    if family == "stairs_down":
        command.zero_()
    c.advance(env, command, torch.arange(4))
    c.update(env, ids, command, ids == 5)
    assert c.last_success.tolist() == [True, False, False, False, False, False]


def test_progress_sampling_and_checkpoint(terrain, monkeypatch):
    c = course(terrain, "random_grid", "high_wall")
    env = make_env(2)
    ids = torch.arange(2)
    cmd = torch.tensor([[0.5, 0, 0], [0.5, 0, 0]])
    env.scene["robot"].data.root_link_pos_w[:, 0] = 4.1
    grid, wall = c.family_ids.tolist()

    def score():
        c.update(env, ids, cmd, torch.zeros(2, dtype=torch.bool))

    score()
    assert c.sampling_probabilities()[wall] / c.base_probabilities[wall] > (
        c.sampling_probabilities()[grid] / c.base_probabilities[grid]
    )
    swapped = c.family_ids.flip(0)
    monkeypatch.setattr(torch, "multinomial", lambda *args, **kwargs: swapped)
    c.resample(ids)
    assert c.family_ids.tolist() == [grid, wall]  # still warming up
    c.episode_counts.fill_(20)
    c.resample(ids)
    assert c.family_ids.tolist() == [wall, grid]
    assert not c.success_streak.any() and not c.failure_streak.any()
    score()
    c.set_initial_families(torch.tensor([grid, wall]))
    assert c.success_streak.tolist() == [1, 0] and c.failure_streak.tolist() == [0, 1]
    c.traversal.passed[1] = True
    score()
    assert c.levels.tolist() == [1, 0]
    score()
    assert c.levels.tolist() == [1, 1]  # Wall promotion takes two wins.
    score()
    assert c.levels.tolist() == [2, 1]
    env.scene["robot"].data.root_link_pos_w.zero_()
    for _ in range(3):
        score()
    assert c.levels.tolist() == [1, 1]
    score()
    assert c.levels.tolist() == [1, 0]

    state = c.state_dict()
    restored = curriculums.TerrainCurriculum(terrain, 3)
    restored.load_state_dict(state)
    assert torch.equal(restored.bank, c.bank[[0, 1, 0]])
    assert torch.equal(restored.success_ema, c.success_ema)
    assert torch.equal(restored.episode_counts, c.episode_counts)
    old = {
        k: state[k]
        for k in (
            "family_ids",
            "levels",
            "control_steps",
            "success_streak",
            "failure_streak",
        )
    }
    legacy = curriculums.TerrainCurriculum(terrain, 1)
    legacy.load_state_dict(old)
    assert legacy.bank[0, grid].tolist() == c.bank[0, grid].tolist()


def test_top_level_policy(terrain):
    c = course(terrain, "stairs_up", "slope_up", "high_wall", "flat")
    c.levels[:3] = 9
    c.success_streak[:] = torch.tensor([1, 2, 2, 0])
    c.traversal.passed[2] = True
    env = make_env(4)
    env.scene["robot"].data.root_link_pos_w[:, 0] = 4.1
    c.update(env, torch.arange(4), torch.ones(4, 3), torch.zeros(4, dtype=torch.bool))
    assert c.levels[0].item() in (0, 5, 6, 7, 8, 9)
    assert c.levels[1:].tolist() == [9, 9, 0]
    assert not c.success_streak.any()


def test_wall_probability_floor_and_relative_weights(terrain):
    c = curriculums.TerrainCurriculum(terrain, 1024)
    c.success_ema.zero_()
    c.success_ema[c.wall] = 1
    probs = c.sampling_probabilities()
    assert probs[c.wall].item() == pytest.approx(0.12)
    other = torch.arange(terrain.cols) != c.wall
    assert probs.sum().item() == pytest.approx(1.0)
    assert torch.allclose(probs[other] / 0.88, c.base_probabilities[other] / 0.85)
    c.success_ema.fill_(1)
    c.success_ema[c.wall] = 0
    assert c.sampling_probabilities()[c.wall] > 0.15


def test_cross_level_wall_trials_leave_streaks_intact(terrain):
    terrain.cfg.high_wall_challenge_probability = 1.0
    c = course(terrain, "high_wall", "high_wall", "high_platform")
    ids = torch.arange(3)
    c.levels[:] = torch.tensor([3, 8, 0])
    c.success_streak[0] = 1
    c.failure_streak[1] = 3
    c._store(ids)
    bank = c.bank.clone()
    c.sample_wall_levels(ids)
    assert c.episode_levels.tolist() == [3, 8, 0]
    c.control_steps = 1
    c.sample_wall_levels(ids)
    assert c.episode_levels[0].item() in (4, 5)
    assert c.episode_levels[1:].tolist() == [9, 0]
    env = make_env(3)
    env.scene["robot"].data.root_link_pos_w[:, 0] = 3.0
    c.traversal.passed[:] = True
    c.update(env, ids, torch.ones(3, 3), ids == 1)
    assert c.last_success.tolist() == [True, False, True]
    assert torch.equal(c.bank[:, c.wall], bank[:, c.wall])
    assert c.episode_counts[c.wall] == 2
    assert c.success_streak[2] == 1
    c.set_initial_families(torch.full_like(ids, c.traversal.platform))
    c.sample_wall_levels(ids)
    assert not c.episode_levels.any()


def test_wall_finetune_levels_and_origins(terrain, monkeypatch):
    terrain.cfg.high_wall_finetune = True
    terrain.cfg.flat_min_fraction = 0.0  # This test prescribes 600 wall draws.
    n = 600
    c = curriculums.TerrainCurriculum(terrain, n)
    ids = torch.arange(n)
    c.set_initial_families(torch.full_like(ids, c.wall))
    monkeypatch.setattr(torch, "rand", lambda *a, **kw: (ids.float() + 0.5) / n)
    c.sample_wall_levels(ids)
    assert torch.bincount(c.episode_levels).tolist() == [
        0,
        0,
        0,
        40,
        40,
        40,
        150,
        150,
        90,
        90,
    ]
    terrain.bind(torch.arange(10)[:, None, None].expand(-1, terrain.cols, 3))
    assert torch.equal(c.origins(ids)[:, 0], c.episode_levels)
    assert torch.equal(c.state_dict()["episode_levels"], c.episode_levels)
    assert c.levels.max() <= 3


def test_wall_timeout_needs_both_hind_feet_and_continuous_clearance(terrain):
    c = course(terrain, "high_wall", "high_wall", "high_wall", "high_platform")
    env = make_env(4)
    data = env.scene["robot"].data
    data.root_link_pos_w[:, 0] = 2.5
    data.site_pos_w[:, :, 0] = 2.2
    data.site_pos_w[1, 3, 0] = 2.0
    data.root_link_pos_w[2, 1] = 4.1
    cmd = torch.ones(4, 3)

    def advance():
        return c.advance(env, cmd, torch.arange(4))

    for _ in range(49):
        assert not advance().any()
    data.root_link_pos_w[2, 1] = 0
    assert advance().tolist() == [True, False, False, False]
    data.root_link_pos_w[0, 0] = 2.4
    data.site_pos_w[1, 3, 0] = 2.2
    assert not advance().any()
    data.root_link_pos_w[0, 0] = 2.5
    for _ in range(48):
        assert not advance().any()
    assert advance().tolist() == [False, True, False, False]
    c.reset(torch.tensor([1]), torch.zeros(1, 2))
    assert advance().tolist() == [True, False, False, False]


def test_flat_minimum_on_spawn_partial_reset_and_resize(terrain, monkeypatch):
    c = curriculums.TerrainCurriculum(terrain, 1024)
    assert (c.family_ids == c.flat).sum() >= 154
    grid = terrain.family_names.index("random_grid")
    families = torch.full((1024,), grid)
    families[:140] = c.wall
    c.set_initial_families(families)
    assert (c.family_ids == c.flat).sum() == 154
    assert (c.family_ids == c.wall).sum() == 140
    c.episode_counts.fill_(100)
    ids = torch.where(c.family_ids == c.flat)[0][:10]
    before = c.family_ids.clone()
    monkeypatch.setattr(
        torch, "multinomial", lambda *args, **kwargs: torch.full_like(ids, grid)
    )
    c.resample(ids)
    assert torch.equal(c.family_ids, before)
    state = c.state_dict()
    state["family_ids"].fill_(grid)
    restored = curriculums.TerrainCurriculum(terrain, 64)
    restored.load_state_dict(state)
    assert (restored.family_ids == c.flat).sum() == 10
    assert not restored.levels[restored.family_ids == c.flat].any()
    assert torch.equal(restored.bank, c.bank[:64])
    assert torch.equal(restored.episode_counts, c.episode_counts)
