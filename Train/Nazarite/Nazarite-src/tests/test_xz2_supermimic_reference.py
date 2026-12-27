"""Regression checks for the XZ2 reference observations and rewards."""

import json
from importlib import import_module

import pytest
import torch

ROOT = "nazarite.NZ-tasks.SuperMimic-Moe.xz2"
mdp = import_module(f"{ROOT}.mdp.reference_task")
config = import_module(f"{ROOT}.config.xz2_supermimic_config")
deployment = import_module(f"{ROOT}.rl.deployment")
training = import_module(f"{ROOT}.rl.training")


@pytest.mark.parametrize("mode", ["Flat", "Rough"])
def test_reference_training_budget(mode):
    task_id = f"Nazarite-XZ2-SuperMimic-{mode}"
    args = training.SuperMimicTrainConfig(num_envs=1024, max_iterations=30_000)
    cfg, _, _ = training._resolve_task_config(task_id, args)
    algo = training.algorithm_config(cfg)
    real = cfg.env.num_envs * algo.collect_steps
    assert real == 2560
    assert algo.imag_batch * algo.horizon / real == 6.4
    assert algo.wm_batch * algo.wm_updates * algo.wm_window / real == 8
    assert real * algo.lr_decay_iterations == (
        153_600_000 if mode == "Rough" else 102_400_000
    )
    assert cfg.runner.max_iterations == 30_000
    assert algo.lr_final_frac == (0.10 if mode == "Rough" else 0.03)


def test_override_decay_independently_of_training_limit():
    task_id = "Nazarite-XZ2-SuperMimic-Rough"
    args = training.SuperMimicTrainConfig(lr_decay_iterations=25_000)
    cfg, _, _ = training._resolve_task_config(task_id, args)
    assert cfg.algo.lr_decay_iterations == 25_000
    assert cfg.runner.max_iterations == 100_000
    with pytest.raises(ValueError, match="lr_decay_iterations"):
        training._resolve_task_config(
            task_id, training.SuperMimicTrainConfig(lr_decay_iterations=0)
        )


def test_wall_finetune_resume_schedule(tmp_path):
    task_id = "Nazarite-XZ2-SuperMimic-Rough"
    resume = tmp_path / "model.pt"
    torch.save({"iteration": 50_000}, resume)
    snapshot = tmp_path / "task_config.json"
    old = {"algo": {"lr_decay_iterations": 40_000, "lr_final_frac": 0.03}}
    snapshot.write_text(json.dumps({"config": old}))
    args = training.SuperMimicTrainConfig(resume=resume, continue_run=True)
    regular, _, _ = training._resolve_task_config(task_id, args)
    assert regular.algo.lr_decay_iterations == 40_000
    assert regular.algo.lr_final_frac == 0.03
    tune = training.SuperMimicTrainConfig(
        resume=resume, continue_run=True, wall_finetune=True
    )
    cfg, _, _ = training._resolve_task_config(task_id, tune)
    assert cfg.terrain.high_wall_finetune
    assert cfg.algo.lr_decay_start_iteration == 50_000
    assert cfg.algo.lr_decay_iterations == 20_000
    assert cfg.algo.learning_rate == 1e-4
    assert cfg.algo.lr_final_frac == 0.10
    snapshot.write_text(json.dumps({"config": cfg.to_dict()}))
    torch.save({"iteration": 55_000}, resume)
    restored, _, _ = training._resolve_task_config(task_id, args)
    assert restored.terrain.high_wall_finetune
    assert restored.algo.lr_decay_start_iteration == 50_000
    warm, _, _ = training._resolve_task_config(
        task_id, training.SuperMimicTrainConfig(resume=resume)
    )
    assert warm.algo.lr_decay_start_iteration == 0
    with pytest.raises(ValueError, match="wall-finetune"):
        training._resolve_task_config("Nazarite-XZ2-SuperMimic-Flat", tune)


def make_task_and_state():
    cfg = config.XZ2SuperMimicCfg()
    task = mdp.XZ2ReferenceTaskModel(
        cfg, torch.zeros(12), torch.tensor([[-1.0, 1.0]] * 12), None
    )
    spec = task.spec
    state = mdp.TaskState(
        torch.zeros(2, spec.state_dim),
        torch.zeros(2, spec.memory_dim),
        torch.tensor([[0.0, 0.0, 0.0], [0.8, 0.0, 0.0]]),
        torch.zeros(2, spec.context_dim),
    )
    state.physical[:, 3] = -1
    return task, state


def test_reference_observation_and_export():
    task, state = make_task_and_state()
    state.physical[:, mdp.ANGULAR_BODY] = 2
    state.physical[:, mdp.JOINT_OFFSET] = 0.5
    state.context[:, mdp.CONTEXT_ENCODER_BIAS] = 0.01
    state.physical[:, mdp.JOINT_VELOCITY] = 3
    state.memory[:, mdp.PREVIOUS_ACTION] = 4
    obs = task.observe(state)
    assert obs.shape == (2, 47)
    torch.testing.assert_close(obs[:, :3], torch.full((2, 3), 2.0))
    torch.testing.assert_close(obs[:, 6:18], torch.full((2, 12), 0.51))
    torch.testing.assert_close(obs[:, 18:30], torch.full((2, 12), 3.0))
    torch.testing.assert_close(obs[:, 30:42], torch.full((2, 12), 4.0))
    torch.testing.assert_close(obs[:, 42:45], state.command)
    torch.testing.assert_close(obs[:, 45:], torch.tensor([[0.0, 0.0], [0.0, 1.0]]))
    torch.testing.assert_close(task.observe(state, noisy=True)[:, 30:], obs[:, 30:])
    scan = torch.zeros(2, 77)
    features = task.privileged_from_scan(state, scan)
    assert features.shape == (2, 262)
    assert (task.spec.state_dim, task.spec.delta_dim, task.spec.context_dim) == (
        129,
        80,
        28,
    )
    action = torch.zeros(2, 12)
    inputs = task.model_input_from_scan(state, action, scan)
    assert inputs.shape == (2, task.model_input_dim) == (2, 239)
    torch.testing.assert_close(
        task.supervised_model_input_from_relief(state, action, scan), inputs
    )
    cfg = task.cfg
    actor = deployment.make_actor(task.spec, cfg.algo)
    meta = deployment.deployment_metadata(cfg, algorithm=cfg.algo, actor=actor)
    assert meta["input_shape"] == [None, 235]
    assert meta["actor_input_dim"] == 82
    assert meta["action_scales"] == [0.25, 0.5, 0.5] * 4
    assert [item["width"] for item in meta["observation_layout"]] == [
        3,
        3,
        12,
        12,
        12,
        3,
        2,
    ]
    assert meta["gait_phase"]["observed"]


def test_all_reward_terms_and_contact_threshold():
    task, state = make_task_and_state()
    final = state.detached_clone()
    final.physical[:, 121] = torch.tensor([1.0, 1.01])
    final.memory[:, mdp.CONTACT] = torch.tensor([1.0, 1.0, 1.0, 1.0])
    final.data.requires_grad_()
    action = torch.zeros(2, 12, requires_grad=True)
    failure = torch.zeros(2)
    terms = task.reward_terms(state, action, final, failure)
    scales = task.cfg.to_dict()["reward"]["scales"]
    assert set(terms) == set(scales) and len(terms) == 23
    assert scales["track_angular_velocity"] == 2 and scales["leg_collision"] == -1
    torch.testing.assert_close(terms["leg_collision"], torch.tensor([0.0, 1.0]))
    torch.testing.assert_close(terms["foot_gait"], torch.tensor([0.0, 1.0]))
    torch.testing.assert_close(terms["pose"][0], torch.tensor(1.0))
    torch.testing.assert_close(task.gait_offsets, torch.tensor([0.5, 0.0, 0.5, 0.0]))
    reward = task.reward(state, action, final, failure)
    expected = task.dt * sum(scales[k] * v for k, v in terms.items())
    torch.testing.assert_close(reward, expected)
    grads = torch.autograd.grad(reward.sum(), (action, final.data))
    assert all(torch.isfinite(grad).all() for grad in grads)


def test_standing_masks_all_phase_frames_before_normalization():
    task, _ = make_task_and_state()
    actor = deployment.make_actor(task.spec, task.cfg.algo)
    history = torch.randn(2, 5, 47)
    history[:, -1, 42:45] = torch.tensor([[0.1, 0.0, 0.0], [0.0, 0.0, 0.2]])
    expected = history.clone()
    expected[0, :, 45:] = 0
    torch.testing.assert_close(actor.framed(history), expected)
    torch.testing.assert_close(
        actor.flatten_history(history.flatten(1)), expected.flatten(1)
    )
    stats, current = actor.prepare_statistics(history)
    torch.testing.assert_close(stats.mean, expected.flatten(1).mean(0))
    torch.testing.assert_close(current.mean, expected[:, -1].mean(0))
    torch.testing.assert_close(actor.encode(history), actor.encode(expected))
    torch.testing.assert_close(actor(history.flatten(1)), actor(expected))
    assert history[0, :, 45:].abs().sum() > 0


def test_stuck_uses_signed_body_speed_and_has_directional_gradients():
    task, state = make_task_and_state()
    final = state.detached_clone()
    state.command[:, 0] = torch.tensor([0.6, -0.6])
    final.physical[:, mdp.VELOCITY_HEADING.start] = torch.tensor([0.1, -0.1])
    final.data.requires_grad_()

    def stuck():
        terms = task.reward_terms(state, torch.zeros(2, 12), final, torch.zeros(2))
        return task.cfg.reward.scales.stuck * terms["stuck"]

    score = stuck()
    torch.testing.assert_close(score, torch.tensor([-0.5, -0.5]))
    grad = torch.autograd.grad(score.sum(), final.data)[0][
        :, mdp.VELOCITY_HEADING.start
    ]
    torch.testing.assert_close(grad, torch.tensor([5.0, -5.0]))
    state.command[:] = torch.tensor([[0, 0, 0], [0, 0.6, 0.8]])
    torch.testing.assert_close(stuck(), torch.zeros(2))


def test_joint_speed_and_travel_in_imagination():
    task, _ = make_task_and_state()
    xyz = torch.zeros(2, 3)
    joints = torch.zeros(2, 12)
    state = (xyz, torch.eye(3).expand(2, 3, 3), xyz, xyz, joints, joints)
    delta = torch.zeros(2, 36)
    delta[0, 12:] = 100
    delta[1, 12:] = -100
    predicted = task.dynamics.integrate(state, delta)
    speed = torch.tensor([15.0, -15.0])[:, None].expand_as(joints)
    torch.testing.assert_close(predicted[-1], speed)
    torch.testing.assert_close(predicted[-2], speed * task.dt)


def test_task_control_overrides_and_legacy_snapshot():
    env = import_module(f"{ROOT}.xz2_supermimic_env_cfg")
    loading = import_module(f"{ROOT}.config.loading")
    cfg = config.XZ2SuperMimicCfg()
    assert cfg.commands.rel_standing_envs == 0.15
    old = config.XZ2SuperMimicCfg().to_dict()
    old["control"].pop("velocity_limit")
    old["control"]["delay_max_lag"] = 4
    old["control"]["stiffness"]["hip"] = 35.5
    loading.apply_settings(cfg, old, replace_mappings=True)
    assert cfg.control.stiffness["hip"] == 32.5 and cfg.control.delay_max_lag == 3
    loading.apply_settings(
        cfg, {"control": {"stiffness": {"thigh": 40}, "delay_max_lag": 2}}
    )
    robot = env._make_robot_cfg(cfg)
    actuators = robot.articulation.actuators
    assert [a.stiffness for a in actuators] == [32.5, 40, 35.5]
    assert [a.damping for a in actuators] == [1.9, 1.9, 1.8]
    assert all(a.delay_max_lag == 2 and a.delay_update_period == 4 for a in actuators)
    assert robot.velocity_limit == 15


def test_real_actuator_delay_partial_reset_and_substep_speed_cap():
    adapter = import_module(f"{ROOT}.rl.transition_adapter")
    cfg = config.XZ2SuperMimicCfg()
    cfg.env.num_envs = 3
    cfg.domain_randomization.enabled = False
    cfg.control.delay_min_lag = cfg.control.delay_max_lag = 2
    env = adapter.XZ2TransitionAdapter(cfg, device="cpu")
    try:
        env.reset()
        raw, robot = env.raw_env, env.robot
        default = robot.data.default_joint_pos
        assert "self_collision" not in raw.scene.sensors
        # Every joint gets a distinct target, exposing ordering and lag mistakes.
        scale = torch.tensor([0.25, 0.5, 0.5] * 4)
        for i in range(9):
            action = (torch.arange(12) + i).float().expand(3, -1) * 0.01
            raw.action_manager.process_action(action)
            raw.action_manager.apply_action()
            raw.scene.write_data_to_sim()
            expected = default.clone()
            if i >= 2:
                expected += (action - 0.02) * scale
            if i == 4:
                env.reset(torch.tensor([1]))
            if 4 <= i <= 6:
                expected[1] = default[1]
            torch.testing.assert_close(raw.sim.data.ctrl[:], expected)

        dt = cfg.sim.timestep
        v = raw.sim.data.qvel[:]
        q = raw.sim.data.qpos[:]
        v[:] = torch.tensor([30.0] * 6 + [25.0, -20.0, 5.0] * 4)
        initial = q.clone()
        q[:, 7:] += dt * v[:, 6:]
        robot.update(dt)
        torch.testing.assert_close(v[:, :6], torch.full((3, 6), 30.0))
        speeds = torch.tensor([15.0, -15.0, 5.0] * 4).expand(3, -1)
        torch.testing.assert_close(v[:, 6:], speeds)
        torch.testing.assert_close(q[:, :7], initial[:, :7])
        torch.testing.assert_close(q[:, 7:], initial[:, 7:] + dt * speeds)
    finally:
        env.close()
