"""XZ1 environment settings that map TGI's simulator randomization."""

from nazarite.config.train_config.xz1.tgi_env_cfg import Nazarite_TGI_XZ1
from nazarite.TGI.mdp.interface import CMD_DIM, PROPRIO_DIM, SYSTEM_STATE_DIM


def test_tgi_randomization_matches_the_reference_context_contract():
    cfg = Nazarite_TGI_XZ1(num_envs=1)

    assert cfg.sim.mujoco.timestep == 0.005
    assert cfg.decimation == 4
    assert cfg.sim.mujoco.timestep * cfg.decimation == 0.02
    assert cfg.episode_length_s == 8.0
    play_cfg = Nazarite_TGI_XZ1(play=True, num_envs=1)
    assert play_cfg.sim.mujoco.timestep == 0.005
    assert play_cfg.decimation == 4
    assert CMD_DIM == 3
    assert PROPRIO_DIM == 48
    assert SYSTEM_STATE_DIM == 36

    assert "push_robot" not in cfg.events
    assert "pd_gains" not in cfg.events
    assert "effort_limits" not in cfg.events
    assert "pseudo_inertia" not in cfg.events
    assert cfg.events["foot_friction"].params["ranges"] == (0.3, 1.2)
    assert cfg.events["base_com"].params["ranges"] == {
        0: (-0.025, 0.025),
        1: (-0.025, 0.025),
        2: (-0.03, 0.03),
    }
    assert cfg.scene.entities["robot"].articulation is not None
    assert all(
        actuator.delay_hold_prob == 1.0 and actuator.delay_update_period == 100_000
        for actuator in cfg.scene.entities["robot"].articulation.actuators
    )
