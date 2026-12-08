"""Isaac Lab simulation boundary for the five original G1 HoST tasks."""

import numpy as np
import torch
import trimesh

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.terrains.height_field.utils import convert_height_field_to_mesh
from isaaclab.terrains.utils import create_prim_from_mesh

from .config import load_config, xyzw_to_wxyz
from .env_cfg import HoSTEnvCfg
from .state import make_state
from .terrain import height_field


class HoSTEnv(DirectRLEnv):
    cfg: HoSTEnvCfg

    def __init__(self, cfg, render_mode=None, task_name=None, **kwargs):
        if task_name is not None and task_name != cfg.task_name:
            raise ValueError("Registered task and configuration do not match")
        self.legacy_cfg, _ = load_config(cfg.task_name)
        super().__init__(cfg, render_mode, **kwargs)
        self.task = make_state(cfg.task_name, self.num_envs, self.device, self.robot.body_names, cfg.randomize)
        self.task.cfg.seed = cfg.seed
        # find_joints preserves the policy's original joint order rather than the simulator order.
        indices, _ = self.robot.find_joints(self.task.dof_names, preserve_order=True)
        self.joint_ids = torch.tensor(indices, device=self.device, dtype=torch.long)
        contact_ids, _ = self.contacts.find_bodies(self.robot.body_names, preserve_order=True)
        self.contact_ids = torch.tensor(contact_ids, device=self.device, dtype=torch.long)
        self._actions = torch.zeros(self.num_envs, 23, device=self.device)
        self.group_rewards = torch.zeros(self.num_envs, 4, device=self.device)
        self._randomize_physics()

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot_cfg)
        self.contacts = ContactSensor(ContactSensorCfg(
            prim_path="/World/envs/env_.*/Robot/.*", update_period=0.0, history_length=1,
        ))
        self.scene.clone_environments(copy_from_source=False)
        self.scene.articulations["robot"] = self.robot
        self.scene.sensors["contacts"] = self.contacts
        terrain_cfg = self.legacy_cfg.terrain
        self.task_origins = self.scene.env_origins.clone()
        if terrain_cfg.mesh_type == "plane":
            ground = sim_utils.GroundPlaneCfg(physics_material=self.cfg.sim.physics_material)
            ground.func("/World/ground", ground)
        else:
            heights, origins = height_field(self.cfg.task_name.removeprefix("g1_"), terrain_cfg, np.random.default_rng(self.cfg.seed))
            vertices, faces = convert_height_field_to_mesh(
                heights, terrain_cfg.horizontal_scale, terrain_cfg.vertical_scale, terrain_cfg.slope_treshold,
            )
            vertices[:, :2] -= terrain_cfg.border_size
            create_prim_from_mesh(
                "/World/ground", trimesh.Trimesh(vertices=vertices, faces=faces, process=False),
                physics_material=self.cfg.sim.physics_material,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.3, 0.3)),
            )
            levels = torch.randint(terrain_cfg.num_rows, (self.num_envs,), device=self.device)
            types = (torch.arange(self.num_envs, device=self.device) / (self.num_envs / terrain_cfg.num_cols)).long()
            self.task_origins = torch.tensor(origins, device=self.device)[levels, types]
        self.scene.filter_collisions(global_prim_paths=["/World/ground"])
        light = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.8, 0.8, 0.8))
        light.func("/World/Light", light)

    def _refresh_state(self):
        state = self.task
        state.root_states[:, :3] = self.robot.data.root_pos_w
        state.root_states[:, 3:7] = self.robot.data.root_quat_w[:, [1, 2, 3, 0]]
        state.root_states[:, 7:10] = self.robot.data.root_lin_vel_w
        state.root_states[:, 10:13] = self.robot.data.root_ang_vel_w
        state.dof_pos[:] = self.robot.data.joint_pos[:, self.joint_ids]
        state.dof_vel[:] = self.robot.data.joint_vel[:, self.joint_ids]
        state.rigid_body_states[:, :, :3] = self.robot.data.body_pos_w
        state.rigid_body_states[:, :, 3:7] = self.robot.data.body_quat_w[:, :, [1, 2, 3, 0]]
        state.rigid_body_states[:, :, 7:10] = self.robot.data.body_lin_vel_w
        state.rigid_body_states[:, :, 10:13] = self.robot.data.body_ang_vel_w
        state.contact_forces[:] = self.contacts.data.net_forces_w[:, self.contact_ids]
        state.refresh_derived()

    def _pre_physics_step(self, actions):
        self._actions = actions.clone()
        self.extras = {}
        self.task.common_step_counter += 1

    def _apply_action(self):
        self._refresh_state()
        torques = self.task.action_torques(self._actions)
        self.robot.set_joint_effort_target(torques, joint_ids=self.joint_ids)
        forces = self.task.external_forces()
        self.robot.set_external_force_and_torque(forces, torch.zeros_like(forces), is_global=True)

    def _get_dones(self):
        self._refresh_state()
        self.task.real_episode_length_buf += 1
        self.task.episode_length_buf.copy_(self.episode_length_buf)
        return self.task.dones()

    def _get_rewards(self):
        self.group_rewards.copy_(self.task.rewards())
        # Gymnasium gets a scalar reward. The HoST adapter consumes all four groups.
        self.extras["reward_groups"] = self.group_rewards
        return self.group_rewards.sum(dim=-1)

    def _get_observations(self):
        self._refresh_state()
        return {"policy": self.task.finish_step()}

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)
        if not hasattr(self, "task"):
            return
        self.extras["episode"] = self.task.reset(env_ids)
        self.robot.reset(env_ids)
        self.contacts.reset(env_ids)
        pos, vel = self.task.initial_joint_state(env_ids)
        self.robot.write_joint_state_to_sim(pos, vel, joint_ids=self.joint_ids, env_ids=env_ids)
        state = self.robot.data.default_root_state[env_ids].clone()
        state[:, :3] = torch.tensor(self.legacy_cfg.init_state.pos, device=self.device)
        state[:, :2] += self.task_origins[env_ids, :2]
        if self.task.variant == "platform":
            state[:, 2] += self.task_origins[env_ids, 2]
            state[:, 0] += self._uniform(1.5, 1.6, len(env_ids))
        elif self.task.variant == "wall":
            state[:, 0] += self._uniform(0.0, 0.05, len(env_ids))
        elif self.task.variant == "slope":
            state[:, 0] += self._uniform(-2.5, -1.5, len(env_ids))
        if self.task.variant in ("platform", "wall", "slope"):
            state[:, 1] += self._uniform(-2.5, 2.5, len(env_ids))
        state[:, 3:7] = torch.tensor(xyzw_to_wxyz(self.legacy_cfg.init_state.rot), device=self.device)
        if self.task.variant == "slope" and self.task.cfg.domain_rand.get("random_pose", False):
            q = state[:, 3:7]
            q[:, 2] = torch.where(torch.rand(len(env_ids), device=self.device) < 0.5, -q[:, 2], q[:, 2])
        self.robot.write_root_pose_to_sim(state[:, :7], env_ids=env_ids)
        self.robot.write_root_velocity_to_sim(state[:, 7:], env_ids=env_ids)

    def _uniform(self, low, high, count):
        return low + (high - low) * torch.rand(count, device=self.device)

    def _randomize_physics(self):
        """Startup-only physical randomization, matching the original property callbacks."""
        if not self.cfg.randomize:
            return
        rand = self.task.cfg.domain_rand
        view = self.robot.root_physx_view
        ids = torch.arange(self.num_envs, device="cpu")
        torso = self.robot.body_names.index("torso_link")
        masses = view.get_masses().clone()
        original = masses.clone()
        if rand.get("randomize_payload_mass", False):
            low, high = rand.payload_mass_range
            masses[:, torso] += low + (high - low) * torch.rand(self.num_envs)
        if rand.get("randomize_link_mass", False):
            low, high = rand.link_mass_range
            # Original callback ultimately overwrites the payload change with link mass scaling.
            masses = original * (low + (high - low) * torch.rand_like(masses))
        view.set_masses(masses, ids)
        inertias = view.get_inertias().clone()
        inertias *= (masses / original.clamp_min(1e-8)).unsqueeze(-1)
        view.set_inertias(inertias, ids)
        if rand.get("randomize_com_displacement", False):
            com = view.get_coms().clone()
            low, high = rand.com_displacement_range
            offset = low + (high - low) * torch.rand(self.num_envs, 3)
            offset *= torch.tensor([4.0, 4.0, 2.0])
            com[:, torso, :3] += offset
            view.set_coms(com, ids)
        material = view.get_material_properties().clone()
        if rand.get("randomize_friction", False):
            low, high = rand.friction_range
            friction = low + (high - low) * torch.rand(self.num_envs, 1)
            material[:, :, 0] = friction
            material[:, :, 1] = friction
        if rand.get("randomize_restitution", False):
            low, high = rand.restitution_range
            material[:, :, 2] = low + (high - low) * torch.rand(self.num_envs, 1)
        view.set_material_properties(material, ids)
