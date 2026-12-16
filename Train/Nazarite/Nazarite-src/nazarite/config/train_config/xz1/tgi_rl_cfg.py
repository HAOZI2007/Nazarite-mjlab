"""Task registration settings for the custom TGI training runner."""

from dataclasses import dataclass
from typing import Literal

from mjlab.rl import RslRlBaseRunnerCfg


@dataclass
class XZ1TGIRunnerCfg(RslRlBaseRunnerCfg):
    class_name: str = "nazarite.TGI.xz1.training.runner:TGIOnPolicyRunner"
    max_iterations: int = 30_000
    save_interval: int = 2_000
    logger: Literal["wandb", "tensorboard"] = "tensorboard"
    experiment_name: str = "xz1_tgi"
    resume: bool = False
    upload_model: bool = False


def xz1_tgi_runner_cfg() -> XZ1TGIRunnerCfg:
    return XZ1TGIRunnerCfg()
