"""Register the independent XZ2 HIM task."""

from mjlab.tasks.registry import register_mjlab_task
from nazarite.HIM.xz2.env_cfg import Nazarite_HIM_Complex_Terrain_XZ2
from nazarite.HIM.xz2.rl_cfg import xz2_him_runner_cfg
from nazarite.HIM.common.rl.runner import HIMOnPolicyRunner

register_mjlab_task(
    task_id="Nazarite-HIM-Complex-Terrain-XZ2",
    env_cfg=Nazarite_HIM_Complex_Terrain_XZ2(),
    play_env_cfg=Nazarite_HIM_Complex_Terrain_XZ2(play=True),
    rl_cfg=xz2_him_runner_cfg(),
    runner_cls=HIMOnPolicyRunner,
)
