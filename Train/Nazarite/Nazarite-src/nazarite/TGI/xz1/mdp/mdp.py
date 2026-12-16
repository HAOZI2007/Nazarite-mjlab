"""Differentiable MDP heads shared by the simulator and imagination: state, rewards and terminations.

State ``S = (p, R, v, w, q, qd)``: base position, rotation, linear and angular velocity, joint positions and
velocities. Contact-dependent rewards use the world model's foot-contact probabilities and contact forces, the terrain
under the feet and the clearances of the body's collision spheres.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ..constants import EFFORT_LIMIT, FOOT_RADIUS, KD, KP, NUM_FEET, NUM_J
from .interface import (
    CMD_DIM,
    FootholdScan,
    JointMap,
    policy_proprio,
    system_state,
)
from .kinematics import Kinematics
from .rotations import mat_to_6d, quat_to_mat, yaw_mat
from .terrain import TerrainFeatures

INV_DIM = 6 + 3 + 3 + NUM_J + NUM_J  # height comes from the terrain features


@dataclass
class RewardCfg:
    """Velocity-command tracking and locomotion rewards, expressed per second."""

    w_term: float = -500.0  # termination
    qd_lim: float = 7.5  # ANYdrive velocity limit (rad/s)
    w_self: float = -2.0  # sum over sphere / foot pairs of different legs of clamp((self_margin - gap) / self_margin, 0, 1)
    self_margin: float = 0.05
    # foot impact (the world model's contact forces, K["ff"]): anti-stomping
    w_impact: float = -3.0  # sum over feet of max(|F_foot| - impact_n, 0) / 100 N
    impact_n: float = 600.0
    w_power: float = -0.002  # mechanical power: sum_j |tau_j qd_j| (W), tau from the PD law (constants.KP / KD)
    term_angle: float = 1.4
    term_height: float = 0.25  # base above the terrain under it
    term_floor: float = (
        -2.5
    )  # absolute base height (m) below which the robot has fallen into a floorless gap
    term_clear: float = (
        0.0  # a forbidden collision sphere closer than this to the terrain (m)
    )
    w_lin: float = 2.0
    std_lin: float = 0.5
    w_ang: float = 2.0
    std_ang: float = math.sqrt(0.5)
    w_upright: float = 0.25
    std_upright: float = math.sqrt(0.2)
    w_pose: float = 2.5
    w_limits: float = -1.0
    w_action_rate: float = -0.1
    w_clearance: float = -2.0
    clearance_target: float = 0.1
    w_slip: float = -0.1
    w_body_ang_vel: float = -0.05
    w_gait: float = 0.25
    w_foothold: float = -3.0
    w_still: float = -1.0
    w_dev_hip: float = -1.0
    w_lin_z: float = -0.5
    w_ang_xy: float = -0.05
    cmd_threshold: float = 0.05
    walking_threshold: float = 0.05
    running_threshold: float = 1.5


def unflatten_state(x: torch.Tensor):
    return (
        x[..., 0:3],
        quat_to_mat(x[..., 3:7]),
        x[..., 7:10],
        x[..., 10:13],
        x[..., 13 : 13 + NUM_J],
        x[..., 13 + NUM_J : 13 + 2 * NUM_J],
    )


def invariant_features(S) -> torch.Tensor:
    """Heading/position-invariant features: tilt (6D), body-frame velocities, joints."""
    _, R, v, w, q, qd = S
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat(
        (mat_to_6d(H.transpose(-1, -2) @ R), (Rt @ v.unsqueeze(-1)).squeeze(-1), (Rt @ w.unsqueeze(-1)).squeeze(-1),
         q, qd), -1)  # fmt: skip


def normalize_xi(xi: torch.Tensor) -> torch.Tensor:
    """Dynamics-relevant context only; the encoder bias (xi[4:4+NUM_J]) only affects observations."""
    e = xi[..., 4 + NUM_J :]
    return torch.cat(((xi[..., :1] - 0.75) / 0.45, xi[..., 1:4] / 0.05, e[..., 0:1] / 0.15 - 1, e[..., 1:2] / 0.075 - 1,
                      (e[..., 2:3] - 1.1) / 0.4, e[..., 3:4] / 2 - 1, e[..., 4:5] / 5), -1)  # fmt: skip


XI_N_DIM = 9


class MDP:
    def __init__(
        self,
        kin: Kinematics,
        terrain: TerrainFeatures,
        default_q: torch.Tensor,
        joint_names: list[str],
        soft_lo: torch.Tensor,
        soft_hi: torch.Tensor,
        action_scale: torch.Tensor,
        cfg: RewardCfg | None = None,
    ):
        self.kin, self.terrain, self.cfg = kin, terrain, cfg or RewardCfg()
        self.default_q = default_q
        self.action_scale = action_scale
        self.soft_lo, self.soft_hi = soft_lo, soft_hi
        dev = str(default_q.device)
        self.jmap = JointMap(joint_names, dev)
        self.q0_isaac = self.jmap.to_isaac(default_q)
        self.pose_std = torch.tensor(
            [
                0.1 if "hip" in name else 0.2 if "thigh" in name else 0.3
                for name in joint_names
            ],
            device=dev,
        )
        self.m_hip = torch.tensor(
            [float("hip_joint" in name) for name in joint_names], device=dev
        )
        self.scan: FootholdScan | None = None
        # Self-collision pairs between XZ1 foot spheres and configured colliders.
        legs = [n[:2] for n in kin.col_names] + ["FL", "FR", "RR", "RL"]
        ii, jj = [], []
        for i in range(len(legs)):
            for j in range(i + 1, len(legs)):
                if legs[i] != legs[j]:
                    ii.append(i)
                    jj.append(j)
        rad = torch.cat((kin.col_radius, torch.full((4,), FOOT_RADIUS, device=dev)))
        self.self_pairs = (
            torch.tensor(ii, device=dev),
            torch.tensor(jj, device=dev),
            rad[ii] + rad[jj],
        )
        self.critic_dim = (
            INV_DIM
            + terrain.wm_dim
            + NUM_FEET
            + 3 * NUM_FEET
            + CMD_DIM
            + XI_N_DIM
            + terrain.critic_dim
        )

    def _fk(self, S):
        p, R, v, w, q, qd = S
        out = self.kin.forward(p, R, v, w, q, qd, collision=True)
        fp = out[0] - torch.tensor(
            (0.0, 0.0, FOOT_RADIUS), device=p.device
        )  # contact point below the sphere centre
        return (fp,) + tuple(out[1:])

    def context(self, S) -> dict:
        p, R = S[0], S[1]
        fp, fv, rot, bpos, cp = self._fk(S)
        tf, clear, rough, unsup, clr, geo = self.terrain.wm_features(p, R, fp, cp)
        K = {
            "fp": fp,
            "fv": fv,
            "rot": rot,
            "tf": tf,
            "clear": clear,
            "rough": rough,
            "unsup": unsup,
            "hb": tf[..., 0],
            "torso_p": bpos[..., 0, :],
            "torso_R": rot[..., 0, :, :],
            "cp": cp,
            "clr": clr,
            "geo": self._geo(S, geo),
        }
        # gaps between spheres / feet of different legs (..., n_pairs)
        ii, jj, rr = self.self_pairs
        pts = torch.cat(
            (cp, fp + torch.tensor((0.0, 0.0, FOOT_RADIUS), device=p.device)), -2
        )
        K["self_gap"] = (
            torch.sqrt(((pts[..., ii, :] - pts[..., jj, :]) ** 2).sum(-1) + 1e-9) - rr
        )
        return K

    def wm_terrain(self, S) -> torch.Tensor:
        """Only the world model's terrain input ``context(S)["tf"]``."""
        p, R = S[0], S[1]
        fp, _, _, _, cp = self._fk(S)
        return self.terrain.wm_features(p, R, fp, cp)[0]

    def wm_inputs(self, S):
        """World-model inputs from the state: terrain features and the exact contact geometry."""
        p, R = S[0], S[1]
        fp, _, _, _, cp = self._fk(S)
        out = self.terrain.wm_features(p, R, fp, cp)
        return out[0], self._geo(S, out[5])

    def _geo(self, S, geo) -> dict:
        """+ the hinge frames (columns of J) and the joint mask of each contact body, for J^T F."""
        ax, org = self.kin.joint_frames(S[0], S[1], S[4])
        return dict(geo, ax=ax, org=org)

    def min_clearance(self, S) -> torch.Tensor:
        """Smallest clearance of a forbidden collision sphere to the terrain (...,) (non-forbidden ones offset by 1 m)."""
        points = self._fk(S)[4]
        if points.shape[-2] == 0:
            return points.new_full(points.shape[:-2], float("inf"))
        assert self.terrain.term_offset is not None
        return (self.terrain.clearance(points) + self.terrain.term_offset).amin(-1)

    def proprio(
        self,
        S,
        a_prev_mj,
        cmd,
        xi,
        noise: bool = True,
        base_lin_vel: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Policy proprioception: the sim encoder bias xi[4:4+NUM_J] corrupts the joint positions."""
        return policy_proprio(
            S,
            self.jmap.to_isaac(a_prev_mj),
            cmd,
            self.q0_isaac,
            self.jmap,
            bias_mj=xi[..., 4 : 4 + NUM_J],
            base_lin_vel=base_lin_vel,
            noise=noise,
        )

    def system_state(self, S, cmd) -> torch.Tensor:
        return system_state(S, cmd, self.q0_isaac, self.jmap)

    def joint_target(self, a_mj: torch.Tensor) -> torch.Tensor:
        """Joint position setpoint, the action-convention-free world-model input."""
        return self.default_q + self.action_scale * a_mj

    def reward(
        self, S, K, c, a, a_prev, cmd, dt: float, terms: bool = False, prev=None, d=None
    ):
        cf = self.cfg
        _, R, v, w, q, qd = S
        Rt = R.transpose(-1, -2)
        v_b = (Rt @ v.unsqueeze(-1)).squeeze(-1)
        w_b = (Rt @ w.unsqueeze(-1)).squeeze(-1)
        speed = cmd[..., :2].norm(dim=-1) + cmd[..., 2].abs()
        active = (speed > cf.cmd_threshold).float()
        r_lin = torch.exp(-((cmd[..., :2] - v_b[..., :2]) ** 2).sum(-1) / cf.std_lin**2)
        r_ang = torch.exp(-((cmd[..., 2] - w_b[..., 2]) ** 2) / cf.std_ang**2)
        r_extra = cf.w_lin_z * v_b[..., 2] ** 2 + cf.w_ang_xy * w_b[
            ..., :2
        ].square().sum(-1)
        torso_gravity = -K["rot"][..., 0, 2, :]
        r_up = torch.exp(-torso_gravity[..., :2].square().sum(-1) / cf.std_upright**2)
        standing = speed < cf.walking_threshold
        run_scale = speed >= cf.running_threshold
        pose_scale = torch.where(
            run_scale.unsqueeze(-1),
            self.pose_std * 2.5,
            torch.where(standing.unsqueeze(-1), self.pose_std, self.pose_std * 2.0),
        )
        r_pose = torch.exp(-(((q - self.default_q) / pose_scale).square().mean(-1)))
        r_pose *= standing.float()
        r_limits = (torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)).sum(-1)
        foot_speed = K["fv"][..., :2].norm(dim=-1)
        r_clear = (torch.relu(cf.clearance_target - K["clear"]) * foot_speed).sum(
            -1
        ) * active
        r_slip = (K["fv"][..., :2].square().sum(-1) * c).sum(-1) * active
        r_body_ang = w[..., :2].square().sum(-1)
        r_gait = (c * (1.0 - c)).mean(-1) * (speed > 0.2).float()
        r_foothold = (c * K["unsup"].sum(-1)).sum(-1)
        r_still = standing.float() * (1.0 - c).sum(-1)
        r_dev = cf.w_dev_hip * ((q - self.default_q).abs() * self.m_hip).sum(-1)
        r_self = torch.relu(cf.self_margin - K["self_gap"]).sum(-1)
        r_impact = torch.zeros_like(speed)
        if "ff" in K:
            r_impact = (torch.relu(K["ff"] - cf.impact_n) / 100.0).sum(-1)
        tau_u = KP * (self.joint_target(a) - q) - KD * qd
        tau = tau_u.clamp(-EFFORT_LIMIT, EFFORT_LIMIT)
        r_power = torch.sqrt((tau * qd) ** 2 + 1e-6).sum(-1)
        r_action = (a - a_prev).square().sum(-1)
        r_term = torch.zeros_like(speed) if d is None else d
        reward = (
            cf.w_lin * r_lin
            + cf.w_ang * r_ang
            + cf.w_upright * r_up
            + cf.w_pose * r_pose
            + cf.w_limits * r_limits
            + cf.w_action_rate * r_action
            + cf.w_clearance * r_clear
            + cf.w_slip * r_slip
            + cf.w_body_ang_vel * r_body_ang
            + cf.w_gait * r_gait
            + cf.w_foothold * r_foothold
            + cf.w_still * r_still
            + r_dev
            + cf.w_self * r_self
            + cf.w_impact * r_impact
            + cf.w_power * r_power
            + r_extra
            + cf.w_term * r_term
        ) * dt
        return (reward, {}) if terms else reward

    def soft_termination(
        self, S, K, tz: float = 0.02, tt: float = 0.03, tc: float = 0.005
    ) -> torch.Tensor:
        """Differentiable termination probability: tilt, base height above the terrain, fall into a floorless gap,
        forbidden collision sphere at the terrain."""
        R = S[1]
        alive = torch.sigmoid(
            (R[..., 2, 2] - math.cos(self.cfg.term_angle)) / tt
        ) * torch.sigmoid((K["hb"] - self.cfg.term_height) / tz)
        alive = alive * torch.sigmoid((S[0][..., 2] - self.cfg.term_floor) / tz)
        # argmin + gather (compiled amin gave NaN gradients)
        c = K["clr"] + self.terrain.term_offset
        cmin = c.gather(-1, c.detach().argmin(-1, keepdim=True)).squeeze(-1)
        alive = alive * torch.sigmoid((cmin - self.cfg.term_clear) / tc)
        return 1 - alive

    def critic_features(self, S, K, c, cmd, xi_n) -> torch.Tensor:
        p, R = S[0], S[1]
        H = yaw_mat(R)
        feet = (
            (
                H.transpose(-1, -2).unsqueeze(-3)
                @ (K["fp"] - p.unsqueeze(-2)).unsqueeze(-1)
            )
            .squeeze(-1)
            .flatten(-2)
        )
        scan = self.terrain.critic_scan(p, R)
        return torch.cat(
            (
                invariant_features(S),
                K["tf"],
                c,
                feet,
                cmd,
                xi_n,
                scan,
            ),
            -1,
        )
