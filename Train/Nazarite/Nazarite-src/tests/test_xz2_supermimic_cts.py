"""Routing, replay, parameter ownership and a CTS update on CPU."""

from dataclasses import asdict
from importlib import import_module
from types import SimpleNamespace

import pytest
import torch
from torch import nn

ROOT = "nazarite.NZ-tasks.SuperMimic-CTS-Moe"


def module(suffix):
    return import_module(f"{ROOT}.{suffix}")


api = module("common.supermimic")
Seed = module("common.supermimic.buffer").Seed
Replay = module("common.supermimic.buffer").Replay
TaskState = module("common.supermimic.interfaces").TaskState
Learner = module("common.supermimic.learner").Learner
frozen = module("common.supermimic.learner").frozen

SPEC = api.AlgorithmSpec(3, 3, 3, 4, 4, 0, 0, 1, "cts-test", 2)


def config(**overrides):
    values = {
        "wm_hidden": (12, 8),
        "actor_hidden": (12, 8),
        "critic_hidden": (12, 8),
        "teacher_hidden": (12, 8),
        "moe_hidden": (12, 8),
        "moe_expert_num": 2,
        "moe_latent_dim": 5,
        "horizon": 3,
        "imag_batch": 8,
        "critic_epochs": 1,
        "critic_minibatches": 1,
        "compile_imagination": False,
    }
    return api.SuperMimicConfig(**(values | overrides))


def state(values):
    return TaskState(values, values[:, :0], values[:, :1], values[:, :0])


class Task:
    spec = SPEC

    def terrain_scan(self, state, ground_z=None):
        return state.physical[:, :1].square()

    def privileged(self, state):
        return self.privileged_from_scan(state, self.terrain_scan(state))

    def privileged_from_scan(self, state, scan):
        return torch.cat([state.physical, scan], dim=-1)

    def model_input_from_scan(self, state, action, scan):
        return torch.cat([state.physical, action, scan], dim=-1)

    def prepare_imagination(self, state):
        return state.physical[:, 0] * 0

    def integrate_imagination(self, state, action, delta, ground_z):
        return state.physical + delta, ground_z

    def advance(self, previous, action, physical):
        return TaskState(physical, previous.memory, previous.command, previous.context)

    def soft_termination(self, state):
        return state.physical[:, 0] * 0

    def reward(self, previous, action, following, failure):
        return -following.physical.square().mean(-1) - action.square().mean(-1)

    def observe(self, state, noisy=True):
        return torch.cat((state.physical, state.command), -1)

    def body_linear_velocity(self, state):
        return state.physical


class Dynamics(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(7, 3)

    def predict_delta(self, inputs):
        return self.net(inputs) * 0.1


def changed(before, parameters):
    return any(
        not torch.equal(old, new) for old, new in zip(before, parameters, strict=True)
    )


def snapshot(parameters):
    return [parameter.detach().clone() for parameter in parameters]


def members(optimizer):
    return {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }


@pytest.mark.parametrize("optimizer", ["adam", "muon_adam"])
def test_cts_gradient_routing_and_student_export(optimizer):
    torch.manual_seed(8)
    cfg = config(actor_optimizer=optimizer)
    actor = api.make_actor(SPEC, cfg)
    model = Dynamics()
    critic = api.Critic(SPEC.privileged_dim + 1, cfg.critic_hidden)
    task = Task()
    learner = Learner(task, actor, model, critic, cfg)
    assert members(learner.actor_optimizer) == {
        id(p) for p in actor.policy_parameters()
    }
    assert members(learner.student_optimizer) == {
        id(p) for p in actor.encoder.parameters()
    }
    assert not members(learner.actor_optimizer) & members(learner.student_optimizer)

    def seed(batch):
        current = state(torch.randn(batch, 3))
        return Seed(current, task.observe(current)[:, None, :].repeat(1, 2, 1))

    teacher, student = seed(6), seed(2)
    encoder = snapshot(actor.encoder.parameters())
    head = snapshot(actor.actor.parameters())
    priv = snapshot(actor.teacher_encoder.parameters())
    dynamics = snapshot(model.parameters())
    value = snapshot(critic.parameters())
    # A frozen encoder still connects later policy actions to earlier state changes.
    probe = student.history.detach().requires_grad_(True)
    with frozen(actor.encoder):
        (grad,) = torch.autograd.grad(actor(probe).square().sum(), probe)
    assert grad[:, 0].abs().sum() > 0

    learner.improve(teacher, student, freeze_actor=True)
    assert not changed(head, actor.actor.parameters())
    assert not changed(encoder, actor.encoder.parameters())
    assert learner.student_updates.item() == 0
    assert changed(value, critic.parameters())

    # Test student supervision in isolation before running a full concurrent update.
    learner._distill_student(student)
    assert changed(encoder, actor.encoder.parameters())
    assert not changed(head, actor.actor.parameters())
    assert not changed(priv, actor.teacher_encoder.parameters())
    learner.improve(teacher, student)
    assert learner.actor_updates.item() == 1 and learner.student_updates.item() == 2
    assert changed(head, actor.actor.parameters())
    assert changed(priv, actor.teacher_encoder.parameters())
    assert not changed(dynamics, model.parameters())
    assert all(parameter.grad is None for parameter in model.parameters())

    restored = Learner(task, actor, model, critic, cfg)
    restored.load_state_dict(learner.state_dict())
    assert restored.student_updates.item() == 2
    assert len(restored.student_optimizer.state) == len(learner.student_optimizer.state)

    checkpoint_actor = module("xz2.rl.deployment").checkpoint_actor
    policy, _ = checkpoint_actor(
        {
            "format": SPEC.model_id,
            "config": asdict(cfg),
            "spec": asdict(SPEC),
            "actor": actor.state_dict(),
        }
    )
    torch.testing.assert_close(
        torch.jit.script(policy)(student.history), actor(student.history)
    )
    assert not hasattr(policy, "teacher_encoder")


@pytest.mark.parametrize("history_storage", ["full", "frames"])
def test_role_seed_sampling_preserves_state_history_pairing(history_storage):
    replay = Replay(SPEC, 4, 5, "cpu", history_storage=history_storage)
    previous = torch.zeros(4, 2, 4)
    for time in range(12):
        ids = torch.arange(4, dtype=torch.float32)
        current = state(torch.stack((ids, ids * 0 + time, ids * 0), dim=-1))
        frame = Task().observe(current)
        history = torch.cat((previous[:, 1:], frame[:, None]), dim=1)
        done = torch.zeros(4, dtype=torch.bool)
        replay.add(
            current,
            history,
            torch.zeros(4, 3),
            SimpleNamespace(terminated=done, truncated=done),
        )
        previous = history

    subset = replay.sample_seeds(32, env_ids=torch.tensor([1, 3]))
    assert set(subset.state.physical[:, 0].tolist()) == {1.0, 3.0}
    torch.testing.assert_close(subset.history[:, -1], Task().observe(subset.state))
    torch.testing.assert_close(
        subset.history[:, -2, 1], subset.state.physical[:, 1] - 1
    )
    assert replay.sample_seeds(256).state.physical[:, 0].unique().numel() == 4


def test_cts_task_config_is_independent(monkeypatch):
    config_path = ".xz2.config.xz2_supermimic_config"
    source = import_module(
        "nazarite.NZ-tasks.SuperMimic-Moe" + config_path
    ).XZ2SuperMimicCfg
    cts = module(config_path.removeprefix(".")).XZ2SuperMimicCfg
    defaults = cts().terrain.scan_size_m
    monkeypatch.setattr(source.terrain, "scan_size_m", (0.1, 0.1))
    assert cts().terrain.scan_size_m == defaults
