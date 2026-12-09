"""CPU checks for the migrated tasks; run with an Isaac Lab Python environment.

python -m unittest discover -s tests -p 'test_host_lab.py' -v
"""

import math
import sys
import unittest
import xml.etree.ElementTree as ET

import numpy as np
import torch

from host_lab import TASKS
from host_lab.config import URDF, load_config, robot_description, xyzw_to_wxyz
from host_lab.legacy import math as hm
from host_lab.rl.algorithms import PPO
from host_lab.rl.modules import ActorCritic
from host_lab.rl.storage import RolloutStorage
from host_lab.state import make_state
from host_lab.terrain import height_field


def standing_state(task):
    """Compute actual URDF forward kinematics so reward keypoints are non-degenerate."""
    task.dof_pos[:] = task.target_dof_pos
    task.root_states[:, 2] = 0.8
    task.root_states[:, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0])
    tree = ET.parse(URDF).getroot()
    links = {"pelvis": (torch.tensor([0.0, 0.0, 0.8]), torch.tensor([0.0, 0.0, 0.0, 1.0]))}
    remaining = list(tree.findall("joint"))
    while remaining:
        progress = False
        for joint in remaining[:]:
            parent = joint.find("parent").attrib["link"]
            if parent not in links:
                continue
            parent_pos, parent_q = links[parent]
            origin = joint.find("origin")
            xyz = torch.tensor([float(x) for x in origin.attrib.get("xyz", "0 0 0").split()]) if origin is not None else torch.zeros(3)
            rpy = torch.tensor([float(x) for x in origin.attrib.get("rpy", "0 0 0").split()]) if origin is not None else torch.zeros(3)
            q = hm.euler_xyz_to_quat(rpy)
            if joint.attrib["type"] != "fixed":
                axis = torch.tensor([float(x) for x in joint.find("axis").attrib["xyz"].split()])
                angle = task.dof_pos[0, task.dof_names.index(joint.attrib["name"])]
                rotation = torch.cat((axis * torch.sin(angle / 2), torch.cos(angle / 2).reshape(1)))
                q = hm.quat_mul(q, rotation)
            pos = parent_pos + hm.quat_apply(parent_q[None], xyz[None])[0]
            links[joint.find("child").attrib["link"]] = (pos, hm.quat_mul(parent_q, q))
            remaining.remove(joint)
            progress = True
        if not progress:
            raise AssertionError("URDF tree is disconnected")
    for index, name in enumerate(task.body_names):
        pos, q = links[name]
        task.rigid_body_states[:, index, :3] = pos
        task.rigid_body_states[:, index, 3:7] = q
    task.refresh_derived()
    task.real_episode_length_buf[:] = 100
    task.last_dof_pos[:] = task.dof_pos
    task.last_last_dof_pos[:] = task.dof_pos


class TaskTests(unittest.TestCase):
    def test_all_five_tasks_have_valid_rewards_and_observations(self):
        for name in TASKS:
            with self.subTest(task=name):
                task = make_state(name, 3, randomize=False)
                standing_state(task)
                task.action_torques(torch.zeros(3, 23))
                rewards = task.rewards()
                obs = task.finish_step()
                self.assertEqual(rewards.shape, (3, 4))
                self.assertEqual(obs.shape, (3, 456))
                self.assertTrue(torch.isfinite(rewards).all())
                self.assertTrue(torch.isfinite(obs).all())
                self.assertGreater(rewards[:, 0].min().item(), 0)
                self.assertTrue(torch.allclose(task.projected_gravity, torch.tensor([0.0, 0.0, -1.0]).expand(3, -1)))
        self.assertNotIn("isaacgym", sys.modules)

    def test_curriculum_and_partial_reset_preserve_step_rewards(self):
        for name in TASKS:
            with self.subTest(task=name):
                task = make_state(name, 3, randomize=False)
                standing_state(task)
                rewards = task.rewards()
                previous_rewards = rewards.clone()
                previous_force = task.force.clone()
                task.old_headheight[:] = 2
                task.obs_buf[:] = 1
                task.reset(torch.tensor([0, 2]))
                self.assertTrue(torch.equal(rewards, previous_rewards))
                self.assertTrue(torch.equal(task.obs_buf[1], torch.ones(456)))
                self.assertEqual(task.obs_buf[[0, 2]].sum().item(), 0)
                self.assertTrue(torch.all(task.force[[0, 2]] < previous_force[[0, 2]]))
                self.assertTrue(torch.equal(task.force[1], previous_force[1]))

    def test_episode_reward_groups_accumulate_before_reset(self):
        task = make_state("g1_ground", 2, randomize=False)
        standing_state(task)
        total = task.rewards() + task.rewards()
        logs = task.reset(torch.tensor([0]))
        for index, group in enumerate(task.reward_groups):
            self.assertAlmostEqual(logs["rew_" + group].item(), total[0, index].item() / task.max_episode_length_s, places=5)
            self.assertEqual(task.episode_reward_sums[0, index].item(), 0)
            self.assertAlmostEqual(task.episode_reward_sums[1, index].item(), total[1, index].item(), places=5)

    def test_control_clipping_and_slope_settling(self):
        ground = make_state("g1_ground", 2, randomize=False)
        ground.real_episode_length_buf[:] = 100
        torques = ground.action_torques(torch.full((2, 23), 10000.0))
        self.assertTrue((torques.abs() <= ground.torque_limits).all())
        for name in ("g1_slope", "g1_wall"):
            task = make_state(name, 2, randomize=False)
            self.assertEqual(task.action_torques(torch.ones(2, 23)).abs().sum().item(), 0)
            self.assertTrue((task.external_forces()[:, task.base_indices, 0] == -50).all())
            self.assertEqual(task.external_forces()[:, :, 2].sum().item(), 0)

    def test_negative_joint_speed_failure_and_timeout(self):
        task = make_state("g1_ground", 2, randomize=False)
        task.real_episode_length_buf[:] = 100
        task.dof_vel[0, 0] = -301
        task.episode_length_buf[1] = task.max_episode_length
        terminated, truncated = task.dones()
        self.assertEqual(terminated.tolist(), [True, False])
        self.assertEqual(truncated.tolist(), [False, True])

    def test_asset_and_quaternion_mapping(self):
        joints, bodies, limits = robot_description()
        self.assertEqual(len(joints), 23)
        self.assertEqual(len(joints), len(set(joints)))
        self.assertIn("keyframe_head_link", bodies)
        self.assertTrue(all(limit[3] > 0 for limit in limits))
        q = xyzw_to_wxyz([0, -1, 0, 1])
        self.assertAlmostEqual(sum(x * x for x in q), 1)
        self.assertEqual(xyzw_to_wxyz([0, 0, 0, 1]), (1, 0, 0, 0))

    def test_source_configs_match_snapshots_and_valid_robot_names(self):
        from scripts.sync_lab_tasks import LEGACY, VARIANTS, as_dict, load_config as read_source

        namespace = {}
        read_source(LEGACY / "envs/base/base_config.py", namespace)
        read_source(LEGACY / "envs/base/legged_robot_config.py", namespace)
        for variant in VARIANTS:
            with self.subTest(task=variant):
                ns = dict(namespace)
                read_source(LEGACY / f"envs/g1/g1_config_{variant}.py", ns)
                cfg = as_dict(ns["G1Cfg"]())
                train = as_dict(ns["G1CfgPPO"]())
                snapshot, snapshot_train = load_config("g1_" + variant)
                self.assertEqual(cfg, snapshot, "Source config differs; run scripts/sync_lab_tasks.py")
                self.assertEqual(train, snapshot_train, "PPO config differs; run scripts/sync_lab_tasks.py")
                state = make_state("g1_" + variant, 1, randomize=False, env_cfg=cfg)
                self.assertEqual(len(state.left_foot_indices), 1)
                self.assertEqual(len(state.right_foot_indices), 1)

    def test_misspelled_body_names_are_rejected_before_rollout(self):
        cfg, _ = load_config("g1_ground")
        cfg.asset.right_foot_name = "right_ancle_pitch"
        with self.assertRaisesRegex(ValueError, "No robot body matches 'right_ancle_pitch'"):
            make_state("g1_ground", 1, randomize=False, env_cfg=cfg)

    def test_platform_and_wall_geometry(self):
        cfg, _ = load_config("g1_platform")
        heights, origins = height_field("platform", cfg.terrain, np.random.default_rng(1))
        self.assertGreater(heights.max(), 0)
        self.assertTrue((origins[:, :, 2] >= 0.2).all())
        cfg, _ = load_config("g1_wall")
        heights, _ = height_field("wall", cfg.terrain, np.random.default_rng(1))
        self.assertEqual(heights.max(), 200)
        self.assertEqual(heights.min(), 0)


class PPOTests(unittest.TestCase):
    def test_group_returns_and_normalized_weighted_advantages(self):
        storage = RolloutStorage(2, 3, [4], [None], [2], 4, [2.5, 0.1, 1, 1], device="cpu")
        storage.rewards[:] = torch.tensor([1.0, 2.0, 3.0, 4.0])
        storage.compute_returns(torch.zeros(2, 4), gamma=1.0, lam=1.0)
        expected = torch.tensor([3.0, 2.0, 1.0])[:, None, None] * torch.tensor([1.0, 2.0, 3.0, 4.0])
        self.assertTrue(torch.allclose(storage.returns, expected.expand(3, 2, 4)))
        self.assertTrue(torch.allclose(storage.advantages.mean(dim=(0, 1)), torch.zeros(4), atol=1e-6))
        combined = (storage.advantages * torch.tensor([2.5, 0.1, 1, 1])).sum(dim=-1)
        self.assertTrue(torch.allclose(storage.multi_critic_advantages, combined))

    def test_zero_observation_rollout_and_ppo_update(self):
        torch.manual_seed(4)
        policy = ActorCritic(12, 12, 3, 4, actor_hidden_dims=[16, 8], critic_hidden_dims=[16, 8])
        ppo = PPO(policy, [2.5, 0.1, 1, 1], num_learning_epochs=1, num_mini_batches=2,
                  smoothness_lower_bound=0.1, device="cpu")
        ppo.init_storage(4, 8, [12], [None], [3], 4)
        for step in range(8):
            obs = torch.zeros(4, 12) if step == 0 else torch.randn(4, 12)
            ppo.act(obs, obs)
            ppo.process_env_step(torch.randn(4, 4), torch.zeros(4, dtype=torch.bool), {})
        self.assertEqual(ppo.storage.step, 8)
        ppo.compute_returns(torch.randn(4, 12))
        previous = [p.detach().clone() for p in policy.parameters()]
        losses = ppo.update()
        self.assertTrue(all(math.isfinite(loss) for loss in losses))
        self.assertTrue(all(torch.isfinite(p).all() for p in policy.parameters()))
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(previous, policy.parameters())))


if __name__ == "__main__":
    unittest.main()
