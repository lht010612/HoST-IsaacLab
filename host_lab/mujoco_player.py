"""CPU policy playback using unitree_mujoco model resources, without DDS or Isaac Sim."""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch

from .config import load_config, xyzw_to_wxyz
from .rl.modules import ActorCritic
from .state import make_state


TASKS = ("g1_ground", "g1_ground_prone")


class MuJoCoPlayer:
    def __init__(self, checkpoint_path, unitree_root, task_name=None, action_scale=0.25, seed=1):
        try:
            import mujoco
        except ImportError as exc:
            raise RuntimeError("MuJoCo is not available in this Python environment. "
                               "Run: python -m pip install -r requirements-mujoco.txt") from exc
        self.mj = mujoco
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        self.unitree_root = Path(unitree_root).expanduser().resolve()
        if not np.isfinite(action_scale) or action_scale <= 0:
            raise ValueError("action_scale must be finite and positive")
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError("Checkpoint not found: " + str(self.checkpoint_path))
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        recorded_task = checkpoint.get("task_name")
        self.task_name = task_name or recorded_task or "g1_ground"
        if self.task_name not in TASKS:
            raise ValueError("MuJoCo playback currently supports g1_ground and g1_ground_prone; "
                             "other tasks require matching terrain scenes.")
        if recorded_task is not None and recorded_task != self.task_name:
            raise ValueError(f"Checkpoint task {recorded_task} does not match {self.task_name}")
        torch.manual_seed(seed)
        self.state = make_state(self.task_name, 1, randomize=False, env_cfg=checkpoint.get("env_cfg"))
        if checkpoint.get("joint_names", self.state.dof_names) != self.state.dof_names:
            raise ValueError("Checkpoint joint order does not match the HoST G1 robot")
        if self.state.num_obs != 456 or self.state.num_actions != 23 or self.state.num_one_step_obs != 76:
            raise ValueError("Expected a 456-observation, 23-action G1 checkpoint")
        if self.state.cfg.control.control_type != "P":
            raise ValueError("This playback adapter expects the HoST position PD controller")
        _, default_train = load_config(self.task_name)
        train_cfg = checkpoint.get("train_cfg", default_train)
        policy = ActorCritic(456, 456, 23, self.state.cfg.rewards.num_reward_groups,
                             **train_cfg["policy"])
        policy.load_state_dict(checkpoint["model_state_dict"])
        self.actor = policy.actor.eval()
        if not all(torch.isfinite(p).all() for p in self.actor.parameters()):
            raise ValueError("Checkpoint contains non-finite actor parameters")
        self.action_scale = float(action_scale)
        self.checkpoint_iteration = checkpoint.get("iter")
        self.model_path = self.unitree_root / "unitree_robots/g1/g1_23dof.xml"
        self.model = self._build_scene()
        self.data = mujoco.MjData(self.model)
        self._map_joints()
        self.base_id = self.model.body("pelvis").id
        free_joints = np.flatnonzero(self.model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        if len(free_joints) != 1 or self.model.jnt_bodyid[free_joints[0]] != self.base_id:
            raise ValueError("Expected one floating base on the pelvis")
        self.base_qpos = int(self.model.jnt_qposadr[free_joints[0]])
        self.base_qvel = int(self.model.jnt_dofadr[free_joints[0]])
        self.steps = 0
        self.reset()

    def _build_scene(self):
        """Create a flat scene in memory, leaving unitree_mujoco files untouched."""
        if not self.model_path.is_file():
            raise FileNotFoundError("G1 model not found: " + str(self.model_path))
        root = ET.parse(self.model_path).getroot()
        compiler = root.find("compiler")
        if compiler is None:
            compiler = ET.SubElement(root, "compiler")
        mesh_dir = Path(compiler.get("meshdir", "."))
        compiler.set("meshdir", str((self.model_path.parent / mesh_dir).resolve()))
        option = root.find("option")
        if option is None:
            option = ET.SubElement(root, "option")
        option.set("timestep", str(self.state.cfg.sim.dt))
        option.set("gravity", " ".join(map(str, self.state.cfg.sim.gravity)))
        world = root.find("worldbody")
        ET.SubElement(world, "geom", name="host_floor", type="plane", size="10 10 0.05",
                      rgba="0.35 0.4 0.45 1", priority="1",
                      friction=f"{self.state.cfg.terrain.dynamic_friction} 0.02 0.001")
        ET.SubElement(world, "light", pos="0 0 3", dir="0 0 -1", directional="true")
        model = self.mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        return model

    def _map_joints(self):
        joint_ids, motor_ids = [], []
        for name in self.state.dof_names:
            joint_id = self.mj.mj_name2id(self.model, self.mj.mjtObj.mjOBJ_JOINT, name)
            if joint_id < 0 or self.model.jnt_type[joint_id] != self.mj.mjtJoint.mjJNT_HINGE:
                raise ValueError("Missing hinge joint: " + name)
            candidates = np.flatnonzero(
                (self.model.actuator_trntype == self.mj.mjtTrn.mjTRN_JOINT)
                & (self.model.actuator_trnid[:, 0] == joint_id))
            if len(candidates) != 1:
                raise ValueError("Expected one torque motor for " + name)
            motor_id = int(candidates[0])
            if (self.model.actuator_gaintype[motor_id] != self.mj.mjtGain.mjGAIN_FIXED
                    or self.model.actuator_biastype[motor_id] != self.mj.mjtBias.mjBIAS_NONE
                    or not np.isclose(self.model.actuator_gainprm[motor_id, 0], 1)
                    or not np.allclose(self.model.actuator_gear[motor_id], [1, 0, 0, 0, 0, 0])):
                raise ValueError("Expected a unit-gain torque motor for " + name)
            joint_ids.append(joint_id)
            motor_ids.append(motor_id)
        self.joint_ids = np.asarray(joint_ids, dtype=int)
        self.motor_ids = np.asarray(motor_ids, dtype=int)
        self.qpos_ids = self.model.jnt_qposadr[self.joint_ids]
        self.qvel_ids = self.model.jnt_dofadr[self.joint_ids]
        if len(set(self.motor_ids)) != 23:
            raise ValueError("Duplicate motor mapping")

    def _refresh(self):
        state = self.state
        root = state.root_states[0]
        root[:3] = torch.as_tensor(self.data.qpos[self.base_qpos:self.base_qpos + 3].copy())
        quat = self.data.qpos[self.base_qpos + 3:self.base_qpos + 7]
        root[3:7] = torch.as_tensor(quat[[1, 2, 3, 0]].copy())
        root[7:10] = torch.as_tensor(self.data.qvel[self.base_qvel:self.base_qvel + 3].copy())
        # MuJoCo free-joint rotational velocity is local; HoST root states use world angular velocity.
        omega_world = np.empty(3)
        self.mj.mju_rotVecQuat(omega_world, self.data.qvel[self.base_qvel + 3:self.base_qvel + 6], quat)
        root[10:13] = torch.as_tensor(omega_world)
        state.dof_pos[0] = torch.as_tensor(self.data.qpos[self.qpos_ids].copy())
        state.dof_vel[0] = torch.as_tensor(self.data.qvel[self.qvel_ids].copy())
        state.refresh_derived()

    def _observation(self):
        state = self.state
        # Same feature order and scaling as GroundTask.compute_observations;
        # deployment uses exact action scale and no synthetic sensor noise.
        frame = torch.cat((state.base_ang_vel * state.obs_scales.ang_vel, state.projected_gravity,
                           state.dof_pos * state.obs_scales.dof_pos, state.dof_vel * state.obs_scales.dof_vel,
                           state.actions, state.action_rescale), dim=-1)
        frame *= state.real_episode_length_buf[:, None] > state.unactuated_time
        clip = state.cfg.normalization.clip_observations
        state.obs_buf = torch.cat((state.obs_buf[:, state.num_one_step_obs:], frame), dim=-1).clamp(-clip, clip)
        return state.obs_buf

    def reset(self):
        self.mj.mj_resetData(self.model, self.data)
        self.state.reset(torch.tensor([0]))
        self.state.force.zero_()
        self.state.action_rescale.fill_(self.action_scale)
        pos, vel = self.state.initial_joint_state(torch.tensor([0]))
        self.data.qpos[self.qpos_ids] = pos[0].numpy()
        self.data.qvel[self.qvel_ids] = vel[0].numpy()
        init = self.state.cfg.init_state
        self.data.qpos[self.base_qpos:self.base_qpos + 3] = init.pos
        quat = np.asarray(xyzw_to_wxyz(init.rot))
        self.data.qpos[self.base_qpos + 3:self.base_qpos + 7] = quat
        self.data.qvel[self.base_qvel:self.base_qvel + 3] = init.lin_vel
        inverse = quat.copy()
        inverse[1:] *= -1
        self.mj.mju_rotVecQuat(self.data.qvel[self.base_qvel + 3:self.base_qvel + 6],
                             np.asarray(init.ang_vel, dtype=float), inverse)
        self.mj.mj_forward(self.model, self.data)
        self.steps = 0
        self.passive_steps = 0
        self._refresh()
        self._observation()
        self.max_base_height = float(self.state.root_states[0, 2])
        self.peak_torque = 0.0

    @torch.no_grad()
    def step(self, run_policy=True):
        # Keep gravity, damping, and live observation history while waiting for Enter.
        # A zero incremental position action produces only the configured -Kd*qdot torque.
        actions = self.actor(self.state.obs_buf) if run_policy else torch.zeros_like(self.state.actions)
        if not torch.isfinite(actions).all():
            raise FloatingPointError("Non-finite policy action")
        previous_time = self.data.time
        for _ in range(self.state.cfg.control.decimation):
            self._refresh()
            torques = self.state.action_torques(actions)[0].numpy()
            self.data.ctrl[:] = 0  # The six SDK compatibility motors remain idle.
            self.data.ctrl[self.motor_ids] = torques
            self.peak_torque = max(self.peak_torque, float(np.abs(torques).max()))
            self.mj.mj_step(self.model, self.data)
            if (not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all()
                    or not np.isfinite(self.data.qacc).all()):
                raise FloatingPointError("Non-finite MuJoCo state")
            for warning in (self.mj.mjtWarning.mjWARN_BADQPOS, self.mj.mjtWarning.mjWARN_BADQVEL,
                            self.mj.mjtWarning.mjWARN_BADQACC):
                if self.data.warning[warning].number:
                    raise FloatingPointError("MuJoCo reported unstable dynamics: " + warning.name)
        if self.data.time <= previous_time:
            raise FloatingPointError("MuJoCo unexpectedly reset simulation time")
        # mj_step advances qpos; update body transforms before reading the next state.
        self.mj.mj_forward(self.model, self.data)
        self._refresh()
        if run_policy:
            self.steps += 1
        else:
            self.passive_steps += 1
        self.state.real_episode_length_buf += 1
        self.state.episode_length_buf += 1
        self._observation()
        if not torch.isfinite(self.state.obs_buf).all():
            raise FloatingPointError("Non-finite policy observation")
        self.max_base_height = max(self.max_base_height, float(self.state.root_states[0, 2]))
        return self.statistics()

    def statistics(self):
        return {"steps": self.steps, "simulation_time_s": float(self.data.time),
                "passive_steps": self.passive_steps, "policy_time_s": self.steps * self.state.dt,
                "base_height_m": float(self.state.root_states[0, 2]),
                "max_base_height_m": self.max_base_height,
                "upright": float(-self.state.projected_gravity[0, 2]),
                "peak_commanded_torque_nm": self.peak_torque}

    def description(self):
        return {"task": self.task_name, "checkpoint": str(self.checkpoint_path),
                "checkpoint_iteration": self.checkpoint_iteration, "model": str(self.model_path),
                "mujoco_version": self.mj.__version__, "scene": "flat ground (in memory)",
                "observation_dim": self.state.num_obs, "history_frames": 6, "action_dim": 23,
                "action_scale": self.action_scale, "assistance_force_n": 0,
                "physics_dt": float(self.model.opt.timestep), "policy_dt": self.state.dt,
                "joint_names": self.state.dof_names, "motor_ids": self.motor_ids.tolist()}
