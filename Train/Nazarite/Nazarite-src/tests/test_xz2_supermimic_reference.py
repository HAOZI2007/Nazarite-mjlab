"""Regression checks for the XZ2 reference observations and rewards."""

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
    assert real * algo.lr_decay_iterations == 102_400_000
    assert cfg.runner.max_iterations == 30_000
    assert algo.lr_final_frac == 0.03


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
    state.physical[:, mdp.SELF_COLLISION_FORCE] = 123
    torch.testing.assert_close(task.privileged_from_scan(state, scan), features)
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
    assert set(terms) == set(scales) and len(terms) == 22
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
