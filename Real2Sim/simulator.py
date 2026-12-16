"""Vectorized XZ2 trajectory replay using mjlab's MuJoCo Warp simulator."""

import re
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.managers.event_manager import RecomputeLevel
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg

from Real2Sim.config import (
    HIP_THIGH_KD,
    HIP_THIGH_KP,
    JOINT_NAMES,
    NUM_JOINTS,
    NUM_PARAMETERS,
    SHANK_KD,
    SHANK_KP,
    SIM_TIMESTEP,
    TORQUE_LIMIT,
    XZ2_XML,
)
from Real2Sim.data import Trajectory


def delayed_sample_indices(step: int, delays: torch.Tensor) -> torch.Tensor:
    """Return target indices for per-world integer command delays."""
    return torch.clamp(step - delays, min=0)


class XZ2BatchReplay:
    """Evaluate one CMA-ES population in independent mjlab simulation worlds."""

    def __init__(
        self,
        population_size: int,
        device: str = "cuda:0" if torch.cuda.is_available() else "cpu",
        xml_path: str | Path = XZ2_XML,
        timestep: float = SIM_TIMESTEP,
    ):
        self.population_size = int(population_size)
        self.device = device
        self.timestep = float(timestep)
        if not np.isfinite(self.timestep) or self.timestep <= 0:
            raise ValueError("timestep must be finite and positive")
        xml_path = Path(xml_path)
        xml_text = xml_path.read_text(encoding="utf-8")
        xml_text = re.sub(r"<freejoint\s*/>", "", xml_text)
        mesh_dir = (xml_path.parent / "meshes").as_posix() + "/"
        xml_text = xml_text.replace('meshdir="meshes/"', f'meshdir="{mesh_dir}"')
        self.model = mujoco.MjModel.from_xml_string(xml_text)

        self.joint_ids = np.asarray(
            [self.model.joint(name).id for name in JOINT_NAMES], dtype=np.int32
        )
        self.qpos_ids = self.model.jnt_qposadr[self.joint_ids]
        self.dof_ids = self.model.jnt_dofadr[self.joint_ids]
        self.actuator_ids = np.asarray(
            [self.model.actuator(f"{name}_servo").id for name in JOINT_NAMES],
            dtype=np.int32,
        )
        kp = np.asarray(
            [HIP_THIGH_KP if i % 3 != 2 else SHANK_KP for i in range(NUM_JOINTS)]
        )
        kd = np.asarray(
            [HIP_THIGH_KD if i % 3 != 2 else SHANK_KD for i in range(NUM_JOINTS)]
        )
        self.model.actuator_gainprm[self.actuator_ids, 0] = kp
        self.model.actuator_biasprm[self.actuator_ids, 1] = -kp
        self.model.actuator_biasprm[self.actuator_ids, 2] = -kd
        self.model.actuator_forcerange[self.actuator_ids] = (
            -TORQUE_LIMIT,
            TORQUE_LIMIT,
        )
        self.model.opt.timestep = self.timestep

        self.sim = Simulation(
            num_envs=self.population_size,
            cfg=SimulationCfg(mujoco=MujocoCfg(timestep=self.timestep)),
            model=self.model,
            device=device,
        )
        self.sim.expand_model_fields(
            ("dof_armature", "dof_damping", "dof_frictionloss")
        )
        self._joint_ids = torch.as_tensor(self.joint_ids, device=device)
        self._qpos_ids = torch.as_tensor(self.qpos_ids, device=device)
        self._dof_ids = torch.as_tensor(self.dof_ids, device=device)
        self._actuator_ids = torch.as_tensor(self.actuator_ids, device=device)

    def score(
        self, trajectory: Trajectory, parameters: np.ndarray, return_states=False
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Replay a full candidate population and return one MSE per world.

        Encoder bias follows the PACE actuator convention: controller feedback
        uses ``q - bias`` and the scored encoder reading is ``q - bias``. The
        initial simulated pose is shifted by the same bias, matching PACE's
        population reset behavior. Delay zero uses the current target sample.
        Each state is scored before applying that sample's command, matching
        the timestamped data convention.
        """
        values = np.asarray(parameters, dtype=np.float64)
        substeps_float = trajectory.dt / self.timestep
        substeps = int(np.rint(substeps_float))
        if substeps < 1 or not np.isclose(
            substeps_float, substeps, rtol=0.0, atol=1e-5
        ):
            raise ValueError(
                f"Trajectory timestep {trajectory.dt:g} s must be an integer "
                f"multiple of simulation timestep {self.timestep:g} s"
            )
        expected = (self.population_size, NUM_PARAMETERS)
        if values.shape != expected:
            raise ValueError(f"Expected parameter array with shape {expected}")
        if not np.all(np.isfinite(values)):
            raise ValueError("Parameters must contain only finite values")

        device = self.device
        armature = torch.as_tensor(
            values[:, :NUM_JOINTS], device=device, dtype=torch.float32
        )
        damping = torch.as_tensor(
            values[:, NUM_JOINTS : 2 * NUM_JOINTS],
            device=device,
            dtype=torch.float32,
        )
        friction = torch.as_tensor(
            values[:, 2 * NUM_JOINTS : 3 * NUM_JOINTS],
            device=device,
            dtype=torch.float32,
        )
        bias = torch.as_tensor(
            values[:, 3 * NUM_JOINTS : 4 * NUM_JOINTS],
            device=device,
            dtype=torch.float32,
        )
        delays = torch.as_tensor(np.rint(values[:, -1]).astype(np.int64), device=device)

        self.sim.model.dof_armature[:, self._dof_ids] = armature
        self.sim.model.dof_damping[:, self._dof_ids] = damping
        self.sim.model.dof_frictionloss[:, self._dof_ids] = friction
        self.sim.recompute_constants(RecomputeLevel.set_const_0)

        self.sim.reset()
        measured = torch.as_tensor(
            trajectory.measured_position, device=device, dtype=torch.float32
        )
        targets = torch.as_tensor(
            trajectory.target_position, device=device, dtype=torch.float32
        )
        self.sim.data.qpos[:, self._qpos_ids] = measured[0] + bias
        self.sim.data.qvel[:] = 0.0
        self.sim.forward()

        squared_error = torch.zeros(self.population_size, device=device)
        states = (
            torch.empty(
                (self.population_size, len(trajectory.time), NUM_JOINTS),
                device=device,
            )
            if return_states
            else None
        )
        for step in range(len(trajectory.time)):
            measured_frame = self.sim.data.qpos[:, self._qpos_ids] - bias
            error = measured_frame - measured[step]
            squared_error += torch.sum(error.square(), dim=1)
            if states is not None:
                states[:, step] = measured_frame

            target_index = delayed_sample_indices(step, delays)
            delayed_target = targets[target_index]
            self.sim.data.ctrl[:, self._actuator_ids] = delayed_target + bias
            for _ in range(substeps):
                self.sim.step()

        scores = (squared_error / (len(trajectory.time) * NUM_JOINTS)).cpu().numpy()
        if states is None:
            return scores
        return scores, states.cpu().numpy()
