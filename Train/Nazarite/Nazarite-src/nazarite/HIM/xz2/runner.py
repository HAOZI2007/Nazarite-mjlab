"""Checkpoint and ONNX action mapping for XZ2 HIM."""

from nazarite.HIM.common.rl.runner import HIMOnPolicyRunner

from .env_cfg import XZ2_HIM_JOINT_NAMES


class XZ2HIMOnPolicyRunner(HIMOnPolicyRunner):
    """Keep the XZ2 target mapping with the weights that learned it."""

    def _numerical_contract(self) -> dict:
        cfg = self.env.unwrapped.action_manager.get_term("joint_pos").cfg
        if not cfg.use_default_offset or cfg.clip is None:
            raise ValueError("XZ2 HIM requires default angles and joint target limits")
        bounds = [cfg.clip[name] for name in XZ2_HIM_JOINT_NAMES]
        return {
            **super()._numerical_contract(),
            "joint_target_origin": "default_joint_pos",
            "joint_target_lower": ",".join(f"{lo:.6f}" for lo, _ in bounds),
            "joint_target_upper": ",".join(f"{hi:.6f}" for _, hi in bounds),
        }
