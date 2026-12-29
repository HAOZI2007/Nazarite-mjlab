"""XZ2 资产、可微运动学、导出及教师到深度学生的回归测试。"""

import json
from importlib import import_module
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
import pytest
import torch

from nazarite.config.robot_config.xz2_cfg import (
    XZ2_FOOT_GEOMS,
    XZ2_FOOT_SITES,
    XZ2_INIT_STATE,
    XZ2_XML,
    xz2_joint_target_limits,
)

ROOT = "nazarite.NZ-tasks.Supermimic-proof"


def load(name):
    return import_module(f"{ROOT}.{name}")


spec = load("xz2.mdp.state_spec")
reference = load("xz2.config.xz2_reference_supermimic_config")
parkour = load("xz2.config.xz2_parkour_config")
depth = load("xz2.config.xz2_distill_config")
terrain = load("xz2.mdp.terrains")
checkpoints = load("xz2.rl.checkpoints")


def test_mjcf_forward_kinematics_and_foot_velocity():
    model = mujoco.MjModel.from_xml_path(str(XZ2_XML))
    data = mujoco.MjData(model)
    assert tuple(model.joint(i).name for i in range(1, model.njnt)) == spec.JOINT_NAMES
    assert spec.FOOT_NAMES == XZ2_FOOT_SITES
    fk = load("xz2.mdp.reference_kinematics").XZ2Kinematics()
    rng = np.random.default_rng(13)
    for _ in range(4):
        data.qpos[3:7] = rng.normal(size=4)
        data.qpos[3:7] /= np.linalg.norm(data.qpos[3:7])
        data.qpos[7:] = rng.uniform(*model.jnt_range[1:].T)
        data.qvel[:] = rng.normal(size=model.nv)
        mujoco.mj_forward(model, data)
        base = data.body("base_link")
        rot = base.xmat.reshape(3, 3)
        args = [
            base.xpos,
            rot,
            data.qvel[:3],
            rot @ data.qvel[3:6],
            data.qpos[7:],
            data.qvel[6:],
        ]
        tensors = [torch.tensor(x, dtype=torch.float32).unsqueeze(0) for x in args]
        tensors[-2].requires_grad_()
        links, velocity = fk(*tensors)
        expected = [
            data.body(f"{leg}_{part}_link").xpos
            for part in ("thigh", "shank")
            for leg in spec.FOOT_NAMES
        ]
        for j, leg in enumerate(spec.FOOT_NAMES):
            expected.append(data.site(leg).xpos)
            twist = np.empty(6)
            mujoco.mj_objectVelocity(
                model, data, mujoco.mjtObj.mjOBJ_SITE, model.site(leg).id, twist, 0
            )
            np.testing.assert_allclose(velocity[0, j].detach(), twist[3:], atol=2e-6)
        np.testing.assert_allclose(links[0].detach(), expected, atol=1e-6)
        (links.square().sum() + velocity.square().sum()).backward()
        assert torch.isfinite(tensors[-2].grad).all()


def test_xz2_training_budgets(tmp_path):
    train = load("xz2.rl.training")
    distill = load("xz2.rl.distill_training")
    for task_id, mode in train.TASK_MODES.items():
        cfg, _, _ = train._resolve_task_config(task_id, train.SuperMimicTrainConfig())
        assert cfg.terrain.mode == mode
        assert cfg.env.num_envs == 1024
        assert (cfg.runner.max_iterations, cfg.runner.save_interval) == (100_000, 500)
        algo = cfg.algo
        assert (algo.wm_batch, algo.imag_batch, algo.horizon) == (512, 512, 32)
        assert algo.wm_updates * algo.wm_batch == cfg.env.num_envs * algo.collect_steps
        schedule = (40_000, 0.03) if mode == "flat" else (60_000, 0.10)
        assert (algo.lr_decay_iterations, algo.lr_final_frac) == schedule

    student, _, _ = distill._resolve_distill_cfg(
        distill.DistillTrainConfig(teacher_checkpoint=tmp_path / "model.pt")
    )
    assert student.env.num_envs == 1024
    assert (student.distill.max_iterations, student.distill.save_interval) == (
        100_000,
        500,
    )


def test_budget_overrides_and_snapshot(tmp_path):
    train = load("xz2.rl.training")
    task_id = next(k for k, mode in train.TASK_MODES.items() if mode == "parkour")
    source = tmp_path / "task_config.json"
    source.write_text(
        json.dumps({"algo": {"wm_batch": 64, "lr_decay_iterations": 800}})
    )
    args = train.SuperMimicTrainConfig(
        task_config=source, num_envs=32, max_iterations=300, save_interval=25
    )
    cfg, _, _ = train._resolve_task_config(task_id, args)
    assert cfg.commands.parkour and cfg.algo.lr_final_frac == 0.10
    source.write_text(json.dumps({"config": cfg.to_dict()}))
    resumed, _, _ = train._resolve_task_config(
        task_id,
        train.SuperMimicTrainConfig(resume=tmp_path / "model.pt", continue_run=True),
    )
    assert (
        resumed.env.num_envs,
        resumed.runner.max_iterations,
        resumed.runner.save_interval,
    ) == (32, 300, 25)
    assert (resumed.algo.wm_batch, resumed.algo.lr_decay_iterations) == (64, 800)


def test_xz2_stage_contracts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = reference.XZ2ReferenceCfg()
    assert cfg.init_state.default_joint == XZ2_INIT_STATE.joint_pos
    assert len(cfg.to_dict()["reward"]["scales"]) == 24
    parkour.parkour_config(cfg)
    assert len(cfg.to_dict()["reward"]["scales"]) == 29
    layout = terrain.TerrainMap(cfg.terrain)
    assert (layout.rows, layout.cols, len(set(layout.family_names))) == (10, 20, 9)
    assert layout.family_names.count("gap") == 6
    assert depth.XZ2ProofDistillCfg().terrain.asset_path == cfg.terrain.asset_path
    md = load("xz2.rl.deployment").deployment_metadata(cfg)
    assert md["robot"] == "XZ2" and tuple(md["joint_names"]) == spec.JOINT_NAMES
    bounds = xz2_joint_target_limits()
    assert list(
        zip(md["joint_target_lower"], md["joint_target_upper"], strict=True)
    ) == [bounds[name] for name in spec.JOINT_NAMES]
    assert md["joint_velocity_limit_rad_s"] == 15.0
    assert md["joint_effort_limit"] == [31.7] * 12
    assert md["action_scales"] == [0.25, 0.5, 0.5] * 4
    with pytest.raises(ValueError, match="checkpoint format"):
        checkpoints.checkpoint_actor({"format": "supermimic_proof_teacher_v4"})


@pytest.mark.parametrize("mode", ["rough", "flat"])
def test_reverse_stage_switch(mode):
    resolve = load("xz2.config.env_cfgs").resolve_xz2_supermimic_cfg
    cfg = resolve(reference.XZ2ReferenceCfg(), terrain_mode="parkour")
    cfg.algo.horizon = 7
    cfg.terrain.field_cache_dir = "custom_cache"
    assert cfg.commands.parkour and cfg.domain_randomization.parkour_enabled
    cfg = resolve(cfg, terrain_mode=mode)
    assert cfg.terrain.mode == mode and cfg.algo.horizon == 7
    assert cfg.terrain.field_cache_dir == "custom_cache"
    assert not cfg.commands.parkour and not cfg.domain_randomization.parkour_enabled
    assert cfg.to_dict()["reward"] == reference.XZ2ReferenceCfg().to_dict()["reward"]


def make_teacher():
    cfg = reference.XZ2ReferenceCfg()
    task = load("xz2.mdp.reference_task").XZ2ReferenceTaskModel(
        cfg,
        torch.tensor([cfg.init_state.default_joint[n] for n in spec.JOINT_NAMES]),
        torch.tensor([xz2_joint_target_limits()[n] for n in spec.JOINT_NAMES]),
        terrain.PlaneSurface(),
    )
    assert (task.model_input_dim, task.spec.delta_dim, task.spec.privileged_dim) == (
        411,
        102,
        285,
    )
    actor = load("common.supermimic.policy").make_actor(
        task.spec, cfg.algo, task.observation_term_dims, task.actor_symmetry
    )
    return cfg, task, actor.eval()


def test_xz2_teacher_export_roundtrip(tmp_path):
    cfg, _, actor = make_teacher()
    md = load("xz2.rl.deployment").deployment_metadata(cfg)
    md["source_network_precision"] = "fp32"
    paths = load("common.supermimic.export").export_policy(
        actor, tmp_path, iteration=1, metadata=md
    )
    scripted = torch.jit.load(str(paths["pt"]))
    inputs = (torch.randn(2, 450), torch.randn(2, 162), torch.tensor([[1.0], [0.0]]))
    actions = actor(*inputs)
    torch.testing.assert_close(scripted(*inputs), actions)
    torch.testing.assert_close(scripted.encode(inputs[0]), actor.encode(inputs[0]))
    session = ort.InferenceSession(
        str(paths["onnx"]), providers=["CPUExecutionProvider"]
    )
    (output,) = session.run(
        None,
        {k.name: t.numpy() for k, t in zip(session.get_inputs(), inputs, strict=True)},
    )
    torch.testing.assert_close(torch.from_numpy(output), actions, atol=1e-6, rtol=1e-4)
    assert json.loads(paths["metadata"].read_text())["robot"] == "XZ2"


def make_student():
    cfg, task, actor = make_teacher()
    models = load("common.proof_distill.models")
    student = models.ProofEquivariantRssmStudent(
        task.spec,
        cfg.algo,
        task.observation_term_dims,
        task.actor_symmetry,
        depth.XZ2ProofDistillCfg().student,
    )
    student.load_from_teacher(actor)
    return actor, student.eval()


@torch.no_grad()
def test_student_recurrent_onnx_roundtrip(tmp_path):
    _, student = make_student()
    paths = load("common.proof_distill.export").export_student_policy(
        student, tmp_path, iteration=1, metadata={"robot": "XZ2"}
    )
    sessions = {
        key: ort.InferenceSession(str(paths[key]), providers=["CPUExecutionProvider"])
        for key in ("policy", "depth_encoder", "actor")
    }

    def infer(key, *args):
        session = sessions[key]
        feed = {
            k.name: v.numpy() for k, v in zip(session.get_inputs(), args, strict=True)
        }
        return [torch.from_numpy(t) for t in session.run(None, feed)]

    states = [torch.zeros(2, 2, n) for n in (128, 32, 1)]
    for _ in range(3):
        obs = torch.randn(2, 450)
        frames = torch.rand(2, 2, 23, 44)
        expected = student(obs, frames)
        full = infer("policy", obs, frames, *states)
        (encoded,) = infer("depth_encoder", frames)
        split = infer("actor", torch.cat((obs, encoded), -1), *states)
        torch.testing.assert_close(full, split, atol=2e-6, rtol=1e-4)
        torch.testing.assert_close(full[0], expected, atol=1e-6, rtol=1e-4)
        for native, exported in zip(
            student.memory.hidden_state, full[1:3], strict=True
        ):
            torch.testing.assert_close(
                native,
                exported.transpose(0, 1).reshape_as(native),
                atol=2e-6,
                rtol=1e-4,
            )
        states = full[1:4]


def test_blind_student_matches_teacher():
    actor, student = make_student()
    for p in student.gate_head.parameters():
        p.detach().zero_()
    obs = torch.randn(3, 450)
    expected = actor(obs, torch.randn(3, 162), torch.zeros(3, 1))
    actual, ctx = student.forward_with_context(obs, torch.rand(3, 2, 23, 44))
    assert not ctx["gate"].any()
    torch.testing.assert_close(actual, expected)
    student.reset(torch.tensor([True, False, False]))
    for state in student.memory.hidden_state:
        assert not state[[0, 3]].any() and state[[1, 4]].any()


def check_action_targets(env):
    robot = env.scene["robot"].data
    actions = torch.linspace(-6, 6, 36, device="cuda:0").reshape(3, 12)
    manager = env.adapter.raw_env.action_manager
    manager.process_action(actions)
    manager.apply_action()
    meta = load("xz2.rl.deployment").deployment_metadata(env.adapter.cfg)

    def vector(key):
        return actions.new_tensor(meta[key])

    target = vector("default_joint_positions") + actions * vector("action_scales")
    clipped = target.clamp(vector("joint_target_lower"), vector("joint_target_upper"))
    torch.testing.assert_close(robot.joint_pos_target, clipped - robot.encoder_bias)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 仿真")
def test_xz2_parkour_dagger(tmp_path):
    train = load("xz2.rl.training")
    distill = load("xz2.rl.distill_training")
    catalog = load("xz2.config.train_cfg")
    smoke = Path(__file__).resolve().parents[1] / "xz2/config/smoke.json"
    cfg = json.loads(smoke.read_text())
    cfg["terrain"] = {"field_cache_dir": str(tmp_path)}
    teacher_cfg = tmp_path / "teacher.json"
    teacher_cfg.write_text(json.dumps(cfg))
    tiny = tmp_path / "tiny.json"
    cfg["distill"] = {
        "num_learning_epochs": 1,
        "num_steps_per_env": 6,
        "gradient_length": 6,
    }
    tiny.write_text(json.dumps(cfg))
    opts = {"num_envs": 20, "device": "cuda:0", "log_root": str(tmp_path)}
    teacher_id = next(k for k, v in catalog.TASK_MODES.items() if v == "parkour")
    path = train.launch_training(
        teacher_id,
        train.SuperMimicTrainConfig(
            device="cuda:0", log_root=str(tmp_path), task_config=teacher_cfg
        ),
    )
    teacher = path / "model_1.pt"
    path = distill.launch_distillation(
        catalog.DISTILL_TASK_ID,
        distill.DistillTrainConfig(
            **opts,
            teacher_checkpoint=teacher,
            task_config=tiny,
            compile_distill=False,
            max_iterations=2,
            warmup_iterations=1,
        ),
    )
    student = path / "student_2.pt"
    payload = torch.load(student, map_location="cpu", weights_only=False)
    assert payload["num_updates"] == 2
    assert all(torch.isfinite(t).all() for t in payload["student"].values())
    play = load("xz2.rl.playback")
    student_play = load("xz2.rl.distill_playback")
    for factory, ckpt in [
        (lambda **kw: play.make_playback(teacher_id, **kw), teacher),
        (student_play.make_distill_playback_env, student),
    ]:
        env, policy = factory(checkpoint_file=ckpt, num_envs=3, device="cuda:0")
        try:
            assert (
                tuple(env.scene["feet_ground_contact"].primary_names) == XZ2_FOOT_GEOMS
            )
            assert tuple(env.scene["shank_ground_contact"].primary_names) == tuple(
                f"{leg}_shank_link_collision" for leg in XZ2_FOOT_SITES
            )
            check_action_targets(env)
            env.reset()
            for _ in range(4):
                obs = env.get_observations()
                action = policy(obs)
                assert action.shape == (3, 12) and torch.isfinite(action).all()
                env.step(action)
            env.reset(env_ids=torch.tensor([1], device="cuda:0"))
        finally:
            env.close()
