"""Regression checks for the XZ2 reference observations and rewards."""

import json
import math
from importlib import import_module

import pytest
import torch

ROOT = "nazarite.NZ-tasks.SuperMimic-Moe.xz2"
mdp = import_module(f"{ROOT}.mdp.reference_task")
config = import_module(f"{ROOT}.config.xz2_supermimic_config")
deployment = import_module(f"{ROOT}.rl.deployment")
training = import_module(f"{ROOT}.rl.training")
spec = import_module(f"{ROOT}.mdp.state_spec")
physical = import_module(f"{ROOT}.mdp.reference_state")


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
    assert set(terms) == set(scales) and len(terms) == 29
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


def _terms(task, state, final):
    return task.reward_terms(state, torch.zeros(2, 12), final, torch.zeros(2))


def test_flat_stuck_tracks_signed_low_speed_only_on_flat():
    task, state = make_task_and_state()
    state.context[0, spec.CONTEXT_FLAT_TERRAIN] = 1
    final = state.detached_clone()
    for speed in (0.13, -0.13, 0.6, 0.0, 0.1):
        state.command[:, 0] = speed
        final.physical[:, mdp.VELOCITY_HEADING.start] = speed
        raw = _terms(task, state, final)["stuck"]
        if abs(speed) <= 0.1:
            assert not raw.any()
        elif abs(speed) < 0.25:
            torch.testing.assert_close(raw, torch.sigmoid(torch.tensor([-3.0, -0.6])))
        else:
            assert raw[0] == raw[1]


def test_flat_load_balance_support_and_braking():
    task, state = make_task_and_state()
    state.command.zero_()
    state.context[:, spec.CONTEXT_FLAT_TERRAIN] = 1
    final = state.detached_clone()
    force = final.physical[:, physical.FOOT_CONTACT_FORCE].view(2, 4, 3)
    force[0, :, 2] = 40
    force[1, :, 2] = torch.tensor([0, 80, 0, 80])
    terms = _terms(task, state, final)
    torch.testing.assert_close(terms["stand_load_balance"], torch.tensor([0.0, 1.0]))
    torch.testing.assert_close(terms["stand_foot_support"], torch.tensor([0.0, 0.5]))
    force.zero_()
    for speed, expected in ((0, 1.0), (0.3, 0.5), (0.5, 0.0)):
        final.physical[:, mdp.VELOCITY_HEADING.start] = speed
        terms = _terms(task, state, final)
        for key in ("stand_load_balance", "stand_foot_support"):
            torch.testing.assert_close(terms[key], torch.full((2,), expected))
    final.physical[:, mdp.VELOCITY_HEADING.start] = 0
    state.context[0, spec.CONTEXT_FLAT_TERRAIN] = 0
    state.command[1, 0] = 0.13
    terms = _terms(task, state, final)
    assert not terms["stand_load_balance"].any()
    assert not terms["stand_foot_support"].any()


def test_flat_pitch_deadband_load_gradients_and_unchanged_slip():
    task, state = make_task_and_state()
    state.context[:, spec.CONTEXT_FLAT_TERRAIN] = 1
    state.command[1, 0] = 0.13
    final = state.detached_clone()
    pitch = torch.deg2rad(torch.tensor([-6.0, 6.0]))
    final.physical[:, 1] = pitch.sin()
    final.physical[:, 3] = -pitch.cos()
    final.physical[:, physical.FOOT_VELOCITY_XY] = 0.5
    final.physical[:, physical.CONTACT_FOUND] = 1
    force = final.physical[:, physical.FOOT_CONTACT_FORCE].view(2, 4, 3)
    force[0, :, 2] = torch.tensor([5, 75, 5, 75])
    final.data.requires_grad_()
    terms = _terms(task, state, final)
    assert task.cfg.reward.scales.foot_slip == -0.1
    torch.testing.assert_close(terms["foot_slip"], torch.tensor([0.0, 2.0]))
    torch.testing.assert_close(terms["flat_pitch"], torch.full((2,), (4 / 12) ** 2))
    cost = (
        terms["flat_pitch"] + terms["stand_load_balance"] + terms["stand_foot_support"]
    )
    grad = torch.autograd.grad(cost.sum(), final.data)[0]
    assert torch.isfinite(grad).all() and grad[0, 1] < 0 < grad[1, 1]
    z_grad = grad[:, physical.FOOT_CONTACT_FORCE].view(2, 4, 3)[0, :, 2]
    assert z_grad[0] < 0 < z_grad[1]
    final = final.detached_clone()
    final.physical[0, 1] = 0.01
    state.context[1, spec.CONTEXT_FLAT_TERRAIN] = 0
    assert not _terms(task, state, final)["flat_pitch"].any()


def test_flat_walking_posture_replaces_pose_and_keeps_tracking_gate():
    task, state = make_task_and_state()
    state.context[0, spec.CONTEXT_FLAT_TERRAIN] = 1
    state.command[:, 0] = 0.6
    final = state.detached_clone()
    final.physical[:, mdp.JOINT_OFFSET] = torch.tensor([0.15, 0.3, 0.4] * 4)
    assert not _terms(task, state, final)["flat_pose"].any()
    final.physical[:, mdp.VELOCITY_HEADING.start] = 0.6
    terms = _terms(task, state, final)
    assert terms["pose"][0] == terms["flat_pose"][1] == 0
    assert terms["flat_pose"][0].item() == pytest.approx(math.exp(-1))
    assert terms["pose"][1].item() == pytest.approx(
        math.exp(-(1 + (0.3 / 0.35) ** 2 + 0.8**2) / 3)
    )
    assert (
        task.cfg.reward.scales.flat_pose == 0.8 and task.cfg.reward.scales.pose == 0.5
    )
    task.cfg.flat_walk_enabled = False
    old = _terms(task, state, final)
    assert not old["flat_pose"].any() and old["pose"][0] == old["pose"][1]


def test_pre_flat_walk_snapshot_training_and_playback(tmp_path):
    loading = import_module(f"{ROOT}.config.loading")
    path = tmp_path / "task_config.json"
    old = config.XZ2SuperMimicCfg("rough").to_dict()
    old.pop("flat_walk_enabled")
    for key in ("flat_pose", "flat_pitch", "stand_foot_support", "stand_load_balance"):
        old["reward"]["scales"].pop(key)
    old["reward"]["posture"].pop("std_flat_walking")
    old["commands"].pop("rel_low_speed_envs")
    path.write_text(json.dumps({"config": old}))
    assert not loading.load_inference_config(path).flat_walk_enabled
    for flag, expected in ((None, True), (False, False)):
        args = training.SuperMimicTrainConfig(
            resume=tmp_path / "model.pt", continue_run=True, flat_walk_enabled=flag
        )
        cfg, _, _ = training._resolve_task_config("Nazarite-XZ2-SuperMimic-Rough", args)
        assert cfg.flat_walk_enabled is expected
        assert cfg.commands.rel_low_speed_envs == 0.25
        assert cfg.reward.scales.stand_load_balance == -0.5
        assert cfg.reward.posture.std_flat_walking["shank"] == 0.4
    path.write_text(json.dumps({"config": config.XZ2SuperMimicCfg().to_dict()}))
    assert loading.load_inference_config(path).flat_walk_enabled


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


def test_flat_sampling_metrics_and_resampling_in_real_and_imagined_steps():
    adapter = import_module(f"{ROOT}.rl.transition_adapter")
    cfg = config.XZ2SuperMimicCfg()
    cfg.env.num_envs = 3
    cfg.domain_randomization.enabled = False
    cfg.commands.rel_standing_envs = cfg.commands.rel_flat_forward_envs = 0.0
    cfg.commands.rel_low_speed_envs = 1.0
    cfg.commands.resampling_time = (0.04, 0.04)
    env = adapter.XZ2TransitionAdapter(cfg, device="cpu")
    try:
        state = env.reset()
        action = torch.zeros(3, 12)
        for count in (3, 3, 0):
            result = env.step(action)
            assert env.last_metrics["flat_command_draws"] == count
            assert env.last_metrics["flat_low_speed_draws"] == count
            assert env.last_metrics["flat_low_speed_fraction"] == 1
            final = result.final_state
            imagined = env.task.advance(state, action, final.physical)
            for sampled in (final, imagined):
                assert (sampled.command[:, 0] >= 0.11).all()
                assert (sampled.command[:, 0] < 0.30).all()
                assert not sampled.command[:, 1:].any()
            expected = env.task.reward(state, action, final, result.terminated.float())
            torch.testing.assert_close(result.reward, expected)
            state = result.next_state
    finally:
        env.close()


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


def test_standing_variance_history_gradient_and_restart():
    task, state = make_task_and_state()
    state.context[:, spec.CONTEXT_FLAT_TERRAIN] = 1
    state.command.zero_()
    state.memory[:, spec.COMMAND_OVERRIDE] = 1
    initial = state.physical.clone()
    initial[:, physical.FOOT_CONTACT_FORCE].view(2, 4, 3)[:, :, 2] = 40
    first = torch.ones(2, 12, requires_grad=True)
    s1 = task.advance(state, first, initial)
    assert not s1.memory[:, spec.STAND_ACTION_VARIANCE : spec.STAND_ACTIVE].any()
    second = torch.zeros_like(first, requires_grad=True)
    changed = initial.clone()
    changed[:, physical.FOOT_CONTACT_FORCE].view(2, 4, 3)[:, :, 2] = 60
    changed.requires_grad_()
    s2 = task.advance(s1, second, changed)
    terms = task.reward_terms(s1, second, s2, torch.zeros(2))
    decay = math.exp(-task.dt / task.cfg.reward.stand_variance_tau_s)
    expected = torch.full((2,), decay * (1 - decay))
    torch.testing.assert_close(terms["stand_action_variance"], expected)
    torch.testing.assert_close(terms["stand_load_variance"], 0.25 * expected)
    assert not terms["stand_load_balance"].any()  # All feet oscillate together.
    cost = terms["stand_action_variance"] + terms["stand_load_variance"]
    grads = torch.autograd.grad(cost.sum(), (first, second, changed))
    assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads)
    assert (grads[0] > 0).all() and (grads[1] < 0).all()

    stand = s2.detached_clone()
    stand.context[0, spec.CONTEXT_FLAT_TERRAIN] = 0
    stand.command[1, 0] = 0.13
    walking = task.advance(stand, first, initial)
    assert not walking.memory[:, spec.STAND_ACTION_VARIANCE :].any()
    walking = walking.detached_clone()
    walking.command.zero_()
    walking.context[:, spec.CONTEXT_FLAT_TERRAIN] = 1
    restart = task.advance(walking, second, changed)
    assert not restart.memory[:, spec.STAND_ACTION_VARIANCE : spec.STAND_ACTIVE].any()
    constant = task.advance(restart, second, changed)
    assert not constant.memory[:, spec.STAND_ACTION_VARIANCE : spec.STAND_ACTIVE].any()


def test_previous_flat_snapshot_uses_new_training_and_original_play_scales(tmp_path):
    loading = import_module(f"{ROOT}.config.loading")
    settings = config.XZ2SuperMimicCfg("rough").to_dict()
    for key in ("stand_action_variance", "stand_load_variance"):
        settings["reward"]["scales"].pop(key)
    settings["reward"].pop("flat_pitch_scale_deg")
    settings["terrain"].pop("flat_min_fraction")
    path = tmp_path / "task_config.json"
    path.write_text(json.dumps({"config": settings}))
    old = loading.load_inference_config(path)
    assert math.radians(old.reward.flat_pitch_scale_deg) == pytest.approx(1)
    assert old.reward.scales.stand_action_variance == 0
    assert old.reward.scales.stand_load_variance == 0
    args = training.SuperMimicTrainConfig(
        resume=tmp_path / "model.pt", continue_run=True
    )
    new, _, _ = training._resolve_task_config("Nazarite-XZ2-SuperMimic-Rough", args)
    assert new.reward.flat_pitch_scale_deg == 12
    assert new.reward.scales.stand_action_variance == -3
    assert new.reward.scales.stand_load_variance == -1
    assert new.terrain.flat_min_fraction == 0.15
    assert new.reward.scales.foot_slip == old.reward.scales.foot_slip == -0.1


def test_cosine_continuity_on_extension_and_second_resume():
    from types import SimpleNamespace

    learner_cls = import_module(
        "nazarite.NZ-tasks.SuperMimic-Moe.common.supermimic.learner"
    ).Learner
    runner_cls = import_module(f"{ROOT}.rl.runner").XZ2SuperMimicRunner
    cfg = config.XZ2SuperMimicCfg("rough")
    cfg.start_wall_finetune(50_000)
    algo = training.algorithm_config(cfg)
    learner = learner_cls.__new__(learner_cls)
    learner.config = algo
    learner.lr_anchor = None
    for name in ("actor", "model", "critic"):
        setattr(learner, name + "_optimizer", SimpleNamespace(param_groups=[{}]))
    learner.actor_frozen_until = learner.policy_start = 0
    rate = learner.base_rate(63_000)
    checkpoint = {
        "config": vars(algo).copy(),
        "learner": {"critic": {"param_groups": [{"lr": rate}]}},
    }
    algo.lr_decay_iterations = 40_000
    runner = SimpleNamespace(config=algo, iteration=63_000, learner=learner)
    runner_cls._restore_schedule(runner, checkpoint)
    learner.schedule(63_001)
    assert learner.actor_optimizer.param_groups[0]["lr"] == pytest.approx(
        1.38281714e-4, rel=1e-6
    )
    for optimizer in (learner.critic_optimizer, learner.model_optimizer):
        assert optimizer.param_groups[0]["lr"] == pytest.approx(rate)
    assert learner.base_rate(90_000) == pytest.approx(1e-5)
    assert rate > learner.base_rate(75_000) > learner.base_rate(90_000)
    checkpoint["config"] = vars(algo).copy()
    checkpoint["xz2_task"] = {
        "schedule": {
            "anchor": learner.lr_anchor,
            "multiplier": 0.5,
            "ramp_start": 70_000,
        }
    }
    runner.iteration = 75_000
    later = learner.base_rate(82_000)
    learner.lr_anchor = None
    runner_cls._restore_schedule(runner, checkpoint)
    learner.schedule(82_000)
    assert learner.actor_optimizer.param_groups[0]["lr"] == pytest.approx(2 * later)
    assert learner.ramp_start == 70_000
