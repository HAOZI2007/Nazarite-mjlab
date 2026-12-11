"""XZ2 asset, configuration isolation and a real HIM training update."""

import ast
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.scene import Scene, SceneCfg
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.terrains import TerrainEntityCfg
from nazarite.config.robot_config import xz1_cfg, xz2_cfg
from nazarite.HIM.xz2 import env_cfg as xz2

TASK = "Nazarite-HIM-Complex-Terrain-XZ2"


def test_task_clock_motor_parameters_and_configuration_isolation():
    cfg = load_env_cfg(TASK)
    other = load_env_cfg("Nazarite-HIM-Complex-Terrain-XZ1")
    assert cfg.sim.mujoco.timestep == 0.005
    assert cfg.decimation == 4
    assert cfg.sim.mujoco.timestep * cfg.decimation == pytest.approx(0.02)
    assert (other.sim.mujoco.timestep, other.decimation) == (0.002, 10)
    assert set(cfg.rewards) == set(other.rewards)
    assert set(cfg.events) == set(other.events)
    assert set(cfg.terminations) == set(other.terminations)
    assert cfg.scene.terrain is not None and other.scene.terrain is not None
    terrain = cfg.scene.terrain.terrain_generator
    other_terrain = other.scene.terrain.terrain_generator
    assert terrain is not None and other_terrain is not None
    assert set(terrain.sub_terrains) == set(other_terrain.sub_terrains)
    for suffix in (
        "ARMATURE",
        "MOTOR_TORQUE_LIMIT",
        "HIP_THIGH_STIFFNESS",
        "HIP_THIGH_DAMPING",
        "SHANK_STIFFNESS",
        "SHANK_DAMPING",
        "ACTION_SCALE",
    ):
        assert getattr(xz2_cfg, "XZ2_" + suffix) == getattr(xz1_cfg, "XZ1_" + suffix)
    robot = cfg.scene.entities["robot"]
    assert robot.articulation is not None
    for actuator in robot.articulation.actuators:
        assert actuator.delay_max_lag == 3
        assert actuator.delay_update_period == 4
    sensors = {sensor.name: sensor for sensor in cfg.scene.sensors}
    assert sensors["self_collision"].history_length == 4
    assert sensors["leg_ground_contact"].history_length == 8
    assert sensors["base_ground_contact"].history_length == 40
    assert cfg.terminations["base_contact"].params["min_loaded_steps"] == 30
    old_weight = other.rewards["pose"].weight
    cfg.rewards["pose"].weight = 999
    terrain.sub_terrains["high_wall"].wall_height_range = (9.0, 9.0)
    robot.articulation.actuators[0].stiffness = 999
    robot.init_state.joint_pos["FL_hip_joint"] = 1.0
    fresh = xz2.Nazarite_HIM_Complex_Terrain_XZ2()
    assert fresh.rewards["pose"].weight == other.rewards["pose"].weight == old_weight
    assert fresh.scene.entities["robot"].articulation.actuators[0].stiffness == 32
    assert fresh.scene.entities["robot"].init_state.joint_pos["FL_hip_joint"] == 0.0
    assert other_terrain.sub_terrains["high_wall"].wall_height_range == (0.05, 0.30)
    assert fresh.scene.terrain.terrain_generator.sub_terrains[
        "high_wall"
    ].wall_height_range == (0.05, 0.30)
    assert load_rl_cfg(TASK).experiment_name == "xz2_him_complex"
    assert load_runner_cls(TASK).__name__ == "HIMOnPolicyRunner"
    play = load_env_cfg(TASK, play=True)
    assert play.scene.num_envs == 1 and not play.observations["actor"].enable_corruption


def test_xz2_owns_task_modules_without_importing_other_robot_configs():
    directory = Path(xz2.__file__).parent
    for source in directory.glob("*.py"):
        tree = ast.parse(source.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                assert not module.startswith(
                    (
                        "nazarite.config.train_config.xz1",
                        "nazarite.config.train_config.go2",
                        "nazarite.config.robot_config.xz1",
                        "nazarite.mdp.xz1",
                    )
                ), (source.name, module)


def _physics_spec():
    spec = xz2_cfg.get_spec()
    for geom in list(spec.geoms):
        if geom.contype == 0 and geom.conaffinity == 0:
            spec.delete(geom)
    for mesh in list(spec.meshes):
        spec.delete(mesh)
    return spec


def test_native_asset_axes_foot_sites_and_loaded_stance():
    # Load full visual assets once; the actual dynamics checks use primitives.
    model = mujoco.MjModel.from_xml_path(str(xz2_cfg.XZ2_XML))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(
        data.xmat.reshape(-1, 3, 3), np.tile(np.eye(3), (model.nbody, 1, 1)), atol=1e-12
    )
    names = [model.joint(i).name for i in range(1, model.njnt)]
    assert names == list(xz2.XZ2_HIM_JOINT_NAMES)
    for site_name, geom_name in zip(
        xz2_cfg.XZ2_FOOT_SITES, xz2_cfg.XZ2_FOOT_GEOMS, strict=True
    ):
        geom = model.geom(geom_name)
        np.testing.assert_allclose(
            data.site_xpos[model.site(site_name).id],
            data.geom_xpos[geom.id],
            atol=1e-12,
        )
        assert geom.condim == 6
        np.testing.assert_array_equal(geom.friction, [0.4, 0.02, 0.01])
    collision = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    assert collision.sum() == 19
    assert not (model.geom_type[collision] == mujoco.mjtGeom.mjGEOM_MESH).any()
    robot = xz2_cfg.get_xz2_cfg()
    robot.spec_fn = _physics_spec
    model = Scene(
        SceneCfg(
            entities={"robot": robot},
            num_envs=1,
            terrain=TerrainEntityCfg(terrain_type="plane"),
        ),
        "cpu",
    ).compile()
    model.opt.timestep = 0.005
    data = mujoco.MjData(model)
    data.qpos[:] = model.key("init_state").qpos
    for i in range(model.nu):
        name = model.joint(model.actuator_trnid[i, 0]).name.removeprefix("robot/")
        data.ctrl[i] = xz2.XZ2_HIM_STANCE_TARGET[name]
    for _ in range(1000):
        mujoco.mj_step(model, data)
    assert data.qpos[2] == pytest.approx(0.306, abs=0.003)
    np.testing.assert_allclose(data.qpos[3:7], [1, 0, 0, 0], atol=0.003)
    assert np.linalg.norm(data.qvel) < 0.01
    assert not data.warning.number.any()
    assert np.max(np.abs(data.actuator_force)) < xz2_cfg.XZ2_MOTOR_TORQUE_LIMIT


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_full_terrain_managers_terminal_reset_and_ppo_update(tmp_path, device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA device is unavailable")
    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = 4
    assert cfg.scene.terrain is not None
    generator = cfg.scene.terrain.terrain_generator
    assert generator is not None
    generator.num_rows = 1
    generator.num_cols = len(generator.sub_terrains)
    if device == "cpu":
        cfg.scene.entities["robot"].spec_fn = _physics_spec
    cfg.episode_length_s = 0.08
    cfg.seed = 42
    env = ManagerBasedRlEnv(cfg, device=device)
    try:
        observations, _ = env.reset()
        assert observations["actor"].shape == (4, 6, 47)
        assert observations["estimator"].shape == (4, 50)
        assert observations["critic"].shape[1] > 50
        assert env.physics_dt == 0.005 and env.step_dt == 0.02
        robot = env.scene["robot"]
        sites, _ = robot.find_sites(xz2_cfg.XZ2_FOOT_SITES, preserve_order=True)
        assert len(sites) == 4
        saw_terminal = False
        for _ in range(6):
            observations, reward, _, _, _ = env.step(torch.zeros(4, 12, device=device))
            assert torch.isfinite(reward).all()
            assert all(torch.isfinite(value).all() for value in observations.values())
            saw_terminal |= "terminal_observations" in env.extras
        assert saw_terminal
        for manager in (
            env.reward_manager,
            env.termination_manager,
            env.metrics_manager,
        ):
            for term in manager._term_cfgs:
                value = term.func(env, **term.params)
                assert value.shape == (4,) and torch.isfinite(value.float()).all()
        runner_cfg = load_rl_cfg(TASK)
        runner_cfg.num_steps_per_env = 4
        runner_cfg.algorithm.num_learning_epochs = 1
        runner_cfg.algorithm.num_mini_batches = 1
        wrapped = RslRlVecEnvWrapper(env, clip_actions=runner_cfg.clip_actions)
        runner = load_runner_cls(TASK)(
            wrapped, asdict(runner_cfg), log_dir=str(tmp_path), device=device
        )
        actor = runner.alg.actor.mlp[0].weight.detach().clone()
        estimator = runner.alg.estimator.encoder[0].weight.detach().clone()
        runner.learn(num_learning_iterations=2)
        assert not torch.equal(actor, runner.alg.actor.mlp[0].weight)
        assert not torch.equal(estimator, runner.alg.estimator.encoder[0].weight)
        assert runner._nan_recoveries == 0
    finally:
        env.close()
