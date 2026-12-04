"""Robot and model dimensions for the XZ1 TGI port."""

from nazarite.config.robot_config.xz1_cfg import XZ1_XML

NUM_J = 12
NUM_FEET = 4
STATE_DIM = 3 + 4 + 3 + 3 + NUM_J + NUM_J
# Friction, COM offset, encoder bias, joint friction, damping, armature,
# command lag in physics steps, and added base mass.
XI_DIM = 1 + 3 + NUM_J + 5
MAX_LAG = 4  # physics steps of 5 ms -> up to 20 ms actuation latency

KIN_MJCF = str(XZ1_XML)
FOOT_SITES = ("FL", "FR", "RR", "RL")
FOOT_BODIES = tuple(f"{leg}_foot_link" for leg in ("FL", "FR", "RR", "RL"))
FOOT_RADIUS = 0.024
BASE_BODY = "base_link"
# The shipped XZ1 collision model has four collidable foot spheres. Visual leg
# meshes are non-colliding, so the learned contact model predicts feet only.
CONTACT_BODIES = FOOT_BODIES
NUM_CB = len(CONTACT_BODIES)
JOINT_NAMES = tuple(
    f"{leg}_{part}_joint"
    for leg in ("FL", "FR", "RR", "RL")
    for part in ("hip", "thigh", "shank")
)
KP, KD, EFFORT_LIMIT = 32.0, 1.9, 31.7
