"""Independent HIM network and PPO configuration for XZ2."""

from dataclasses import dataclass, field
from typing import Any

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@dataclass
class RslRlHimActorCfg(RslRlModelCfg):
    class_name: str = "rsl_rl.models.him_actor_model:HIMActorModel"
    hidden_dims: tuple[int, ...] = (512, 256, 128)
    distribution_cfg: dict[str, Any] | None = field(
        default_factory=lambda: {
            "class_name": "rsl_rl.modules.distribution:GaussianDistribution",
            "init_std": 1.0,
            "std_type": "scalar",
        }
    )
    num_one_step_obs: int = 47
    history_size: int = 6
    history_term_dims: tuple[int, ...] = (3, 3, 3, 2, 12, 12, 12)
    history_order: str = "frame_major_oldest_first"
    estimator_cfg: dict[str, Any] = field(
        default_factory=lambda: {
            "enc_hidden_dims": (128, 64, 16),
            "tar_hidden_dims": (128, 64),
            "num_prototype": 32,
            "temperature": 3.0,
            "sinkhorn_eps": 0.05,
            "sinkhorn_iters": 3,
        }
    )
    observation_clip: float = 100.0
    action_clip: float = 10.0
    action_observation_slice: tuple[int, int] = (35, 47)


@dataclass
class RslRlHimAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "rsl_rl.algorithms.him_ppo:HIMPPO"
    estimator_learning_rate: float = 1.0e-3
    estimator_max_grad_norm: float = 10.0
    estimator_obs_groups: tuple[str, ...] = ("estimator",)
    # Critic layout: actor frame excluding command, plus privileged velocity.
    estimator_target_slices: tuple[tuple[int, int], ...] = ((0, 6), (9, 47), (47, 50))
    estimator_velocity_slice: tuple[int, int] = (47, 50)


@dataclass
class RslRlHimRunnerCfg(RslRlOnPolicyRunnerCfg):
    # Dataclass constructors intentionally specialize the framework's schema.
    actor: RslRlHimActorCfg = field(default_factory=RslRlHimActorCfg)  # pyright: ignore[reportIncompatibleVariableOverride]
    critic: RslRlModelCfg = field(
        default_factory=lambda: RslRlModelCfg(hidden_dims=(512, 256, 128))
    )
    algorithm: RslRlHimAlgorithmCfg = field(default_factory=RslRlHimAlgorithmCfg)  # pyright: ignore[reportIncompatibleVariableOverride]
    class_name: str = "nazarite.HIM.common.rl.runner:HIMOnPolicyRunner"
    experiment_name: str = "xz2_him_complex"
    num_steps_per_env: int = 100
    max_iterations: int = 100_000
    save_interval: int = 100
    clip_actions: float | None = 10.0
    numerics: dict[str, Any] = field(
        default_factory=lambda: {
            "raw_action_warn": 20.0,
            "raw_observation_abort": 1000.0,
            "history_steps": 8,
        }
    )


def xz2_him_runner_cfg(
    experiment_name: str = "xz2_him_complex",
) -> RslRlHimRunnerCfg:
    """Return a HIM runner whose one-step actor frame is exactly 47-D."""
    actor = RslRlHimActorCfg(
        num_one_step_obs=47,
        history_term_dims=(3, 3, 3, 2, 12, 12, 12),
        action_observation_slice=(35, 47),
        obs_normalization=True,
    )
    algorithm = RslRlHimAlgorithmCfg(
        estimator_obs_groups=("estimator",),
        estimator_target_slices=((0, 6), (9, 47), (47, 50)),
        estimator_velocity_slice=(47, 50),
        learning_rate=5e-4,
        entropy_coef=0.01,
        max_grad_norm=1.0,

    )
    return RslRlHimRunnerCfg(
        actor=actor,
        critic=RslRlModelCfg(hidden_dims=(512, 256, 128), obs_normalization=True),
        algorithm=algorithm,
        obs_groups={"actor": ("actor",), "critic": ("critic",)},
        logger="tensorboard",
        experiment_name=experiment_name,
        num_steps_per_env=100,
    )


__all__ = ["xz2_him_runner_cfg"]