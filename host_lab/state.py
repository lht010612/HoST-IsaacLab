"""Simulator-independent HoST state, controls, resets, and reward kernels.

Joint arrays use the original URDF depth-first order; quaternion arrays use xyzw.
The Isaac Lab boundary performs both conversions explicitly.
"""

import math
from copy import deepcopy
from types import SimpleNamespace

import torch

from .config import config_tree, load_config, robot_description
from .diagnostics import RolloutDiagnostics
from .legacy import math as hm
from .legacy.tasks import GroundTask, GroundProneTask, PlatformTask, SlopeTask, WallTask


class TaskState:
    def __init__(self, task_name, num_envs, device, body_names=None, randomize=True, env_cfg=None):
        self.cfg, self.train_cfg = load_config(task_name)
        if env_cfg is not None:
            self.cfg = config_tree(deepcopy(env_cfg))
        self.cfg.env.num_envs = num_envs
        self.task_name = task_name
        self.variant = task_name.removeprefix("g1_")
        self.device = device
        self.num_envs = num_envs
        self.dof_names, urdf_bodies, limits = robot_description()
        self.body_names = list(body_names if body_names is not None else urdf_bodies)
        self.num_bodies = len(self.body_names)
        self.num_dofs = self.num_dof = self.num_real_dofs = len(self.dof_names)
        self.num_actions = self.cfg.env.num_actions
        self.num_obs = self.cfg.env.num_observations
        self.num_privileged_obs = None
        self.num_one_step_obs = self.cfg.env.num_one_step_observations
        self.actor_proprioceptive_obs_length = self.num_obs
        self.dt = self.cfg.sim.dt * self.cfg.control.decimation
        self.sim_params = SimpleNamespace(dt=self.cfg.sim.dt)
        self.max_episode_length_s = self.cfg.env.episode_length_s
        self.max_episode_length = math.ceil(self.max_episode_length_s / self.dt)
        self.up_axis_idx = 2
        self.obs_scales = self.cfg.normalization.obs_scales
        self.reward_groups = self.cfg.rewards.reward_groups
        self.is_gaussian = self.cfg.rewards.is_gaussian
        self.reward_scales = dict(self.cfg.rewards.scales)
        self.constraints_scales = dict(self.cfg.constraints.scales)
        self.randomize = randomize
        if not randomize:
            for key in self.cfg.domain_rand:
                if key.startswith("randomize_") or key == "delay":
                    self.cfg.domain_rand[key] = False
            self.cfg.noise.add_noise = False
        self._build_indices()
        self.obs_buf = self.zeros(self.num_envs, self.num_obs)
        self.rew_buf = self.zeros(self.num_envs, len(self.reward_groups))
        self.root_states = self.zeros(self.num_envs, 13)
        self.root_states[:, 6] = 1.0
        self.rigid_body_states = self.zeros(self.num_envs, self.num_bodies, 13)
        self.rigid_body_states[:, :, 6] = 1.0
        self.contact_forces = self.zeros(self.num_envs, self.num_bodies, 3)
        self.dof_pos = self.zeros(self.num_envs, self.num_dofs)
        self.dof_vel = torch.zeros_like(self.dof_pos)
        self.base_pos = self.root_states[:, :3]
        self.base_quat = self.root_states[:, 3:7]
        self.rpy = self.zeros(self.num_envs, 3)
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.real_episode_length_buf = torch.zeros_like(self.episode_length_buf)
        self.reset_buf = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.time_out_buf = torch.zeros_like(self.reset_buf)
        raw_limits = torch.tensor(limits, device=device)
        self.hard_dof_pos_limits = raw_limits[:, :2]
        # The original ground task scales the two endpoints (rather than the range).
        self.dof_pos_limits = raw_limits[:, :2] * self.cfg.rewards.soft_dof_pos_limit
        self.dof_vel_limits = raw_limits[:, 2]
        self.torque_limits = raw_limits[:, 3]
        self._init_task_buffers()
        self.joint_pos_target = self.dof_pos.clone()
        self.last_dof_pos = torch.zeros_like(self.dof_pos)
        self.last_last_dof_pos = torch.zeros_like(self.dof_pos)
        self.delay_idx = torch.zeros(num_envs, dtype=torch.long, device=device) if not self.cfg.domain_rand.delay else self.delay_idx
        self.unactuated_time = (50 if self.variant == "slope" else self.cfg.env.unactuated_timesteps) * 0.02 / self.dt
        self._prepare_reward_function()
        self.control_active = torch.zeros(self.num_envs, 1, dtype=torch.bool, device=self.device)
        self.step_reward_terms = {}
        self.diagnostics = RolloutDiagnostics(self)
        self.episode_reward_sums = self.zeros(num_envs, len(self.reward_groups))

    def zeros(self, *shape):
        return torch.zeros(*shape, dtype=torch.float32, device=self.device)

    def _build_indices(self):
        asset = self.cfg.asset

        def body_indices(patterns, exclude=()):
            indices = []
            for pattern in patterns:
                matched = [i for i, name in enumerate(self.body_names)
                           if pattern in name and not any(x in name for x in exclude)]
                if not matched:
                    raise ValueError(f"No robot body matches {pattern!r} for {self.task_name}; "
                                     "check asset body names against the supplied URDF")
                indices.extend(matched)
            return torch.tensor(indices, device=self.device, dtype=torch.long)

        for prefix in ("left_shoulder", "right_shoulder", "left_knee", "right_knee", "left_foot", "right_foot"):
            setattr(self, prefix + "_indices", body_indices([asset[prefix + "_name"]], ("keyframe", "auxiliary")))
        for field, key, exclude in [("feet", "foot_name", ("auxiliary",)), ("base", "base_name", ()),
                                    ("head", "head_name", ()), ("keyframe", "keyframe_name", ())]:
            setattr(self, field + "_indices", body_indices([asset[key]], exclude))
        self.penalised_contact_indices = body_indices(asset.penalize_contacts_on)
        self.termination_contact_indices = body_indices(asset.terminate_after_contacts_on)
        for key, value in asset.items():
            if key.endswith("_joints") and isinstance(value, list):
                indices = [self.dof_names.index(name) for name in value]
                setattr(self, key[:-1] + "_indices", torch.tensor(indices, device=self.device, dtype=torch.long))
        self.hip_joint_indices = torch.cat((self.left_hip_joint_indices, self.right_hip_joint_indices))
        self.hip_roll_joint_indices = torch.cat((self.left_hip_roll_joint_indices, self.right_hip_roll_joint_indices))
        self.hip_pitch_joint_indices = torch.cat((self.left_hip_pitch_joint_indices, self.right_hip_pitch_joint_indices))
        self.all_hip_joint_indices = torch.cat((self.hip_pitch_joint_indices, self.hip_roll_joint_indices, self.hip_joint_indices))
        self.shoulder_roll_joint_indices = torch.cat((self.left_shoulder_roll_joint_indices, self.right_shoulder_roll_joint_indices))
        self.upper_body_joint_indices = torch.cat((self.right_arm_joint_indices, self.left_arm_joint_indices, self.waist_joint_indices))
        self.lower_body_joint_indices = torch.cat((self.all_hip_joint_indices, self.knee_joint_indices, self.ankle_joint_indices))
        for prefix in ("left_upper_body", "right_upper_body", "left_lower_body", "right_lower_body", "left_ankle", "right_ankle"):
            excluded = ("keyframe",) if prefix.endswith("ankle") else ("keyframe", "aux")
            setattr(self, prefix + "_indices", body_indices(asset[prefix + "_names"], excluded))
        for prefix in ("left_thigh", "right_thigh"):
            if prefix + "_name" in asset:
                setattr(self, prefix + "_indices", body_indices([asset[prefix + "_name"]], ("keyframe",)))
        self.tracking_body_names = asset.get("tracking_body_names", [])
        if len(self.head_indices) != 1 or len(self.feet_indices) != 2 or not len(self.base_indices):
            raise ValueError("Missing HoST keypoint bodies; import the supplied URDF with merge_fixed_joints=False")

    def refresh_derived(self):
        self.rpy[:] = hm.get_euler_xyz(self.base_quat)
        self.base_lin_vel[:] = hm.quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel[:] = hm.quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity[:] = hm.quat_rotate_inverse(self.base_quat, self.gravity_vec)

    def action_torques(self, actions):
        self.actions = actions.clamp(-self.cfg.normalization.clip_actions, self.cfg.normalization.clip_actions).clone()
        active = self.real_episode_length_buf[:, None] > self.unactuated_time
        self.control_active = active.detach()
        self.actions *= active
        self.torques = self._compute_torques(self.actions)
        # Wall/slope settle without motor effort; the other tasks retain damping.
        if self.variant in ("slope", "wall"):
            self.torques *= active
        return self.torques

    def external_forces(self):
        forces = self.zeros(self.num_envs, self.num_bodies, 3)
        curriculum = self.cfg.domain_rand if self.variant == "slope" else self.cfg.curriculum
        active = self.real_episode_length_buf > self.unactuated_time
        if curriculum.pull_force:
            mask = active
            if not curriculum.get("no_orientation", False):
                mask = mask & (self.projected_gravity[:, 2] < -0.8)
            forces[:, self.base_indices, 2] = self.force * mask[:, None]
        if self.variant in ("slope", "wall"):
            forces[:, self.base_indices, 0] = -50.0 * (self.real_episode_length_buf < self.unactuated_time)[:, None]
        return forces

    def dones(self):
        self.time_out_buf = self.episode_length_buf >= self.max_episode_length
        limits = self.cfg.domain_rand if self.variant == "slope" else self.cfg.curriculum
        active = self.real_episode_length_buf > self.unactuated_time
        terminated = (torch.abs(self.dof_vel).amax(dim=1) > limits.dof_vel_limit) & active
        terminated |= (torch.linalg.vector_norm(self.base_lin_vel, dim=-1) > limits.base_vel_limit) & active
        if len(self.termination_contact_indices):
            terminated |= torch.linalg.vector_norm(self.contact_forces[:, self.termination_contact_indices], dim=-1).gt(1).any(dim=1)
        feet_height = self.rigid_body_states[:, self.feet_indices, 2].mean(dim=-1)
        if self.variant == "platform":
            terminated |= self.root_states[:, 2] < 0.2
        elif self.variant == "wall":
            terminated |= self.rigid_body_states[:, self.head_indices, 2].squeeze(-1) < 0.2
        elif self.variant == "slope":
            terminated |= self.root_states[:, 2] - feet_height < -0.1
        if self.variant in ("wall", "platform"):
            terminated |= (feet_height > 0.35) & active
        self.reset_buf = terminated | self.time_out_buf
        return terminated, self.time_out_buf

    def rewards(self):
        self.step_reward_terms.clear()
        self.compute_reward()
        rewards = self.rew_buf.clone()
        self.diagnostics.record(self)
        self.episode_reward_sums += rewards
        # The legacy kernel assigns views of the current reward to group logs.
        # Use episode totals and keep resets from changing the returned rewards.
        for index, group in enumerate(self.reward_groups):
            self.episode_sums[group] = self.episode_reward_sums[:, index].clone()
        return rewards

    def finish_step(self):
        self.compute_observations()
        self.obs_buf.clamp_(-self.cfg.normalization.clip_observations, self.cfg.normalization.clip_observations)
        self.last_last_actions.copy_(self.last_actions)
        self.last_actions.copy_(self.actions)
        self.last_dof_vel.copy_(self.dof_vel)
        self.last_root_vel.copy_(self.root_states[:, 7:13])
        self.last_last_dof_pos.copy_(self.last_dof_pos)
        self.last_dof_pos.copy_(self.dof_pos)
        return self.obs_buf

    def reset(self, ids):
        if not len(ids):
            return {}
        logs = {"rew_" + key: value[ids].mean() / self.max_episode_length_s for key, value in self.episode_sums.items()}
        # Curriculum uses the completed episode's head height, before it is cleared.
        self.update_force_curriculum(ids)
        logs.update(force=self.force.mean(), action_scale=self.action_rescale.mean())
        for name in ("last_actions", "last_last_actions", "last_dof_pos", "last_last_dof_pos", "last_dof_vel",
                     "feet_air_time", "old_headheight", "max_headheight", "feet_ori", "episode_length_buf",
                     "real_episode_length_buf", "obs_buf", "actions", "episode_reward_sums"):
            getattr(self, name)[ids] = 0
        self.delay_buffer[:, ids] = 0
        for value in self.episode_sums.values():
            value[ids] = 0
        rand = self.cfg.domain_rand
        for flag, target, bounds in [("randomize_kp", "Kp_factors", "kp_range"), ("randomize_kd", "Kd_factors", "kd_range"),
                                     ("randomize_motor_strength", "motor_strength", "motor_strength_range"),
                                     ("randomize_actuation_offset", "actuation_offset", "actuation_offset_range")]:
            if rand.get(flag, False):
                value = hm.torch_rand_float(*rand[bounds], (len(ids), self.num_dofs), device=self.device)
                if target == "actuation_offset":
                    value *= self.torque_limits
                getattr(self, target)[ids] = value
        if rand.delay:
            self.delay_idx[ids] = torch.randint(rand.max_delay_timesteps, (len(ids),), device=self.device)
        return logs

    def initial_joint_state(self, ids):
        rand = self.cfg.domain_rand
        shape = (len(ids), self.num_dofs)
        if rand.get("randomize_initial_joint_pos", False):
            pos = self.default_dof_pos * hm.torch_rand_float(*rand.initial_joint_pos_scale, shape, self.device)
            pos += hm.torch_rand_float(*rand.initial_joint_pos_offset, shape, self.device)
        elif self.randomize:
            pos = self.default_dof_pos * hm.torch_rand_float(0.5, 1.5, shape, self.device)
            if rand.get("random_pose", False):
                pos += hm.torch_rand_float(-1, 1, shape, self.device)
        else:
            pos = self.default_dof_pos.expand(len(ids), -1).clone()
        return pos.clamp(self.dof_pos_limits[:, 0], self.dof_pos_limits[:, 1]), self.zeros(*shape)


class GroundState(TaskState, GroundTask):
    pass


class GroundProneState(TaskState, GroundProneTask):
    pass


class PlatformState(TaskState, PlatformTask):
    pass


class SlopeState(TaskState, SlopeTask):
    pass


class WallState(TaskState, WallTask):
    pass


STATES = {"ground": GroundState, "ground_prone": GroundProneState, "platform": PlatformState,
          "slope": SlopeState, "wall": WallState}


def make_state(task_name, num_envs, device="cpu", body_names=None, randomize=True, env_cfg=None):
    return STATES[task_name.removeprefix("g1_")](task_name, num_envs, device, body_names, randomize, env_cfg)
