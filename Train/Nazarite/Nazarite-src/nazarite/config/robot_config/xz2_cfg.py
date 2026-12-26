"""XZ2 12-DoF quadruped asset configuration."""

from copy import deepcopy
from pathlib import Path
from xml.etree import ElementTree

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

_PROJECT_ROOT = Path(__file__).resolve().parents[4]
XZ2_XML = _PROJECT_ROOT / "MJCF-Manager" / "Robots" / "XZ2" / "xmls" / "xz2.xml"
assert XZ2_XML.is_file(), f"XZ2 XML not found: {XZ2_XML}"

# Output-side joint inertia.  MuJoCo's armature is already expressed at the
# joint/output side, so the motor rotor inertia is not reflected and added here.
XZ2_OUTPUT_INERTIA = 0.025392063
XZ2_ARMATURE = XZ2_OUTPUT_INERTIA

XZ2_HIP_JOINT_PATTERNS = (r".*_hip_joint", r".*_thigh_joint")
XZ2_SHANK_JOINT_PATTERNS = (r".*_shank_joint",)

XZ2_FOOT_GEOMS = (
    "FL_foot_link_collision",
    "FR_foot_link_collision",
    "RR_foot_link_collision",
    "RL_foot_link_collision",
)
XZ2_FOOT_BODIES = (
    "FL_foot_link",
    "FR_foot_link",
    "RR_foot_link",
    "RL_foot_link",
)
XZ2_HIP_BODIES = (
    "FL_hip_link",
    "FR_hip_link",
    "RR_hip_link",
    "RL_hip_link",
)
XZ2_THIGH_BODIES = (
    "FL_thigh_link",
    "FR_thigh_link",
    "RR_thigh_link",
    "RL_thigh_link",
)
XZ2_SHANK_BODIES = (
    "FL_shank_link",
    "FR_shank_link",
    "RR_shank_link",
    "RL_shank_link",
)
XZ2_BASE_BODY = "base_link"

# Keep sensor/site columns aligned with the MJCF traversal order: FL, FR, RR, RL.
XZ2_FOOT_SITES = ("FL", "FR", "RR", "RL")

# Output-side actuator limit used by the Go2-style position actuator.
XZ2_MOTOR_TORQUE_LIMIT = 31.7
XZ2_HIP_THIGH_STIFFNESS = 32.5
XZ2_HIP_THIGH_DAMPING = 1.9
XZ2_SHANK_STIFFNESS = 35.5
XZ2_SHANK_DAMPING = 1.8


def get_spec() -> mujoco.MjSpec:
    """Load the XZ2 MJCF and let mjlab create its configured actuators."""
    spec = mujoco.MjSpec.from_file(str(XZ2_XML))
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    return spec


XZ2_HIP_ACTUATOR_CFG = BuiltinPositionActuatorCfg(
    target_names_expr=XZ2_HIP_JOINT_PATTERNS,
    stiffness=XZ2_HIP_THIGH_STIFFNESS,
    damping=XZ2_HIP_THIGH_DAMPING,
    effort_limit=XZ2_MOTOR_TORQUE_LIMIT,
    armature=XZ2_ARMATURE,
    delay_min_lag=0,
    delay_max_lag=3,
    delay_update_period=4,
    delay_per_env_phase=False,
)
XZ2_SHANK_ACTUATOR_CFG = BuiltinPositionActuatorCfg(
    target_names_expr=XZ2_SHANK_JOINT_PATTERNS,
    stiffness=XZ2_SHANK_STIFFNESS,
    damping=XZ2_SHANK_DAMPING,
    effort_limit=XZ2_MOTOR_TORQUE_LIMIT,
    armature=XZ2_ARMATURE,
    delay_min_lag=0,
    delay_max_lag=3,
    delay_update_period=4,
    delay_per_env_phase=False,
)

ARTICULATION_CFG = EntityArticulationInfoCfg(
    actuators=(XZ2_HIP_ACTUATOR_CFG, XZ2_SHANK_ACTUATOR_CFG),
    soft_joint_pos_limit_factor=0.95,
)

# Radians of joint target per unit action. All three match the Go2 reference:
# at 0.5 the thigh/shank explored twice the joint range per unit action, which
# (with kp 32/35) tripled the torque authority of an action and made the front
# thighs swing to vertical and stub on step edges.
XZ2_ACTION_SCALE = {
    r".*_hip_joint": 0.25,
    r".*_thigh_joint": 0.25,
    r".*_shank_joint": 0.25,
}


def xz2_joint_target_limits() -> dict[str, tuple[float, float]]:
    """Encoder target bounds in radians, matching the six-decimal deployment table."""
    root = ElementTree.parse(XZ2_XML)
    limits = {}
    for joint in root.findall("./worldbody//joint"):
        lower, upper = map(float, joint.attrib["range"].split())
        limits[joint.attrib["name"]] = (round(lower, 6), round(upper, 6))
    return limits


# Preserve the stance used before the 50% rear-bias pose update.
XZ2_INIT_JOINT_POS_BACKUP_2026_12_08 = {
    "FL_hip_joint": 0.000000000000,
    "FL_thigh_joint": 0.830000000000,
    "FR_hip_joint": 0.000000000000,
    "FR_thigh_joint": 0.830000000000,
    "RR_hip_joint": 0.000000000000,
    "RR_thigh_joint": 0.830000000000,
    "RL_hip_joint": 0.000000000000,
    "RL_thigh_joint": 0.830000000000,
    "FL_shank_joint": -1.870267263455,
    "FR_shank_joint": -1.860488595511,
    "RR_shank_joint": -1.870598527538,
    "RL_shank_joint": -1.863542117261,
}

XZ2_INIT_STATE = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.306),
    rot=(1.0, 0.0, 0.0, 0.0),
    lin_vel=(0.0, 0.0, 0.0),
    ang_vel=(0.0, 0.0, 0.0),
    # Keep the feet clear of the floor with the 50% rear-bias joint stance.
    joint_pos={
        "FL_hip_joint": 0.000000000000,
        "FL_thigh_joint": 0.977980000000,
        "FR_hip_joint": 0.000000000000,
        "FR_thigh_joint": 0.977980000000,
        "RR_hip_joint": 0.000000000000,
        "RR_thigh_joint": 0.977980000000,
        "RL_hip_joint": 0.000000000000,
        "RL_thigh_joint": 0.977980000000,
        "FL_shank_joint": -1.849010000000,
        "FR_shank_joint": -1.836710000000,
        "RR_shank_joint": -1.849410000000,
        "RL_shank_joint": -1.840960000000,
    },
    joint_vel={r".*": 0.0},
)


def get_xz2_cfg() -> EntityCfg:
    """Return the XZ2 asset configuration without changing any task."""
    return EntityCfg(
        init_state=deepcopy(XZ2_INIT_STATE),
        collisions=(),
        spec_fn=get_spec,
        articulation=deepcopy(ARTICULATION_CFG),
    )
