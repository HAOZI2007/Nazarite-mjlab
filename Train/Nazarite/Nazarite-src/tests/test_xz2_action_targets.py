"""Check both XZ2 policies against the deployment joint order and encoder limits."""

from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nazarite.HIM.xz2.env_cfg import Nazarite_HIM_Complex_Terrain_XZ2
from nazarite.HIM.xz2.rl_cfg import xz2_him_runner_cfg

MOE = "nazarite.NZ-tasks.SuperMimic-Moe.xz2"
moe = import_module(MOE + ".config")
NAMES = import_module(MOE + ".mdp.state_spec").JOINT_NAMES
MOE_SCALES = [0.25, 0.5, 0.5] * 4
DEFAULT = [
    0,
    0.97798,
    -1.84901,
    0,
    0.97798,
    -1.83671,
    0,
    0.97798,
    -1.84941,
    0,
    0.97798,
    -1.84096,
]
LOWER = [
    -0.523599,
    -1.570796,
    -2.722714,
    -1.047198,
    -1.570796,
    -2.722714,
    -1.047198,
    -1.570796,
    -2.722714,
    -0.523599,
    -1.570796,
    -2.722714,
]
UPPER = [
    1.047198,
    1.570796,
    -0.689405,
    0.523599,
    1.570796,
    -0.689405,
    0.523599,
    2.617994,
    -0.689405,
    1.047198,
    2.617994,
    -0.689405,
]


@pytest.mark.parametrize(
    "factory",
    [
        Nazarite_HIM_Complex_Terrain_XZ2,
        moe.xz2_supermimic_flat_env_cfg,
        moe.xz2_supermimic_rough_env_cfg,
    ],
)
def test_xz2_targets(factory):
    cfg = factory()
    term = cfg.actions["joint_pos"]
    pose = cfg.scene.entities["robot"].init_state.joint_pos
    assert [pose[name] for name in NAMES] == DEFAULT
    assert term.use_default_offset and set(term.clip) == set(NAMES)
    # Exercise the installed MjLab term on CPU with a minimal robot data sink.
    default = torch.tensor(DEFAULT).repeat(4, 1)
    bias = torch.full_like(default, 0.01)
    targets = torch.empty_like(default)
    robot = SimpleNamespace(
        data=SimpleNamespace(default_joint_pos=default, encoder_bias=bias),
        find_joints_by_actuator_names=lambda _: (list(range(12)), list(NAMES)),
        set_joint_position_target=lambda target, joint_ids: targets.copy_(target),
    )
    env = SimpleNamespace(num_envs=4, device="cpu", scene={"robot": robot})
    action = term.build(env)
    raw = torch.tensor([0.0, -20.0, 20.0, 0.4])[:, None].expand(-1, 12).clone()
    if factory is Nazarite_HIM_Complex_Terrain_XZ2:
        limit = xz2_him_runner_cfg().clip_actions
        assert limit == 10
        raw = raw.clamp(-limit, limit)
        scale = 0.25
    else:
        scale = torch.tensor(MOE_SCALES)
    expected = (default + raw * scale).clamp(torch.tensor(LOWER), torch.tensor(UPPER))
    action.process_actions(raw)
    action.apply_actions()
    torch.testing.assert_close(action.raw_action, raw)
    torch.testing.assert_close(targets, expected - bias)
    torch.testing.assert_close(targets[0] + bias[0], default[0])


def test_him_checkpoint_target_mapping():
    from nazarite.HIM.xz2.runner import XZ2HIMOnPolicyRunner

    cfg = Nazarite_HIM_Complex_Terrain_XZ2().actions["joint_pos"]
    runner = object.__new__(XZ2HIMOnPolicyRunner)
    runner.alg = SimpleNamespace(get_policy=lambda: xz2_him_runner_cfg().actor)
    manager = SimpleNamespace(get_term=lambda name: SimpleNamespace(cfg=cfg))
    runner.env = SimpleNamespace(unwrapped=SimpleNamespace(action_manager=manager))
    contract = runner._numerical_contract()
    assert contract["joint_target_origin"] == "default_joint_pos"
    assert list(map(float, contract["joint_target_lower"].split(","))) == LOWER
    assert list(map(float, contract["joint_target_upper"].split(","))) == UPPER


def test_moe_rejects_compensated_config():
    loading = import_module(MOE + ".config.loading")
    with pytest.raises(ValueError, match="Legacy XZ2"):
        loading.apply_settings(
            moe.resolve_xz2_supermimic_cfg(), {"stance": {"precompensation": {}}}
        )


def test_moe_export():
    module = import_module(MOE + ".rl.deployment")
    cfg = moe.resolve_xz2_supermimic_cfg()
    meta = module.deployment_metadata(
        cfg,
        algorithm=cfg.algo,
        actor=SimpleNamespace(observation_dim=47, history_length=5),
    )
    assert "stance" not in cfg.to_dict()
    assert "stance_precompensation" not in meta
    assert meta["default_joint_positions"] == DEFAULT
    assert meta["joint_target_lower"] == LOWER
    assert meta["joint_target_upper"] == UPPER
    assert meta["action_scales"] == MOE_SCALES


@pytest.mark.parametrize("frame_dim", [45, 47])
def test_moe_history_preserves_large_actions(frame_dim):
    from sim2sim.xz2.supermimic_moe.policy import SuperMimicMoEPolicy

    raw = np.array([[16, -14] * 6], dtype=np.float32)
    policy = SuperMimicMoEPolicy.__new__(SuperMimicMoEPolicy)
    policy.session = SimpleNamespace(run=lambda *_: [raw])
    policy.input_name, policy.output_name = "obs", "actions"
    policy.frame_dim = frame_dim
    policy.episode_step = 0
    policy.history = None
    np.testing.assert_array_equal(policy.step(np.zeros(frame_dim)), raw[0])
    np.testing.assert_array_equal(policy.last_action, raw[0])


def test_sim2sim_targets():
    from sim2sim.xz2.him.main import SCENE, XZ2IO
    from sim2sim.xz2.supermimic_moe.main import SuperMimicXZ2IO

    for cls in (XZ2IO, SuperMimicXZ2IO):
        io = cls(SCENE, (0.0, 0.0, 0.306), 0.0)
        np.testing.assert_allclose(io.action_offset, DEFAULT)
        np.testing.assert_allclose(io.data.ctrl[io.ctrl_ids], DEFAULT)
        for value, expected in ((-20, LOWER), (20, UPPER)):
            io.send_target(io.action_offset + io.action_scale * value)
            np.testing.assert_allclose(io.data.ctrl[io.ctrl_ids], expected)
