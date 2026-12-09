"""Check policy-interface contracts against the local Unitree MuJoCo robot."""

import importlib.util
import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from host_lab.config import load_config, robot_description
from host_lab.mujoco_player import MuJoCoPlayer
from host_lab.rl.modules import ActorCritic


UNITREE_ROOT = Path(os.environ.get("UNITREE_MUJOCO_PATH", str(Path.home() / "unitree_mujoco")))
AVAILABLE = (importlib.util.find_spec("mujoco") is not None
             and (UNITREE_ROOT / "unitree_robots/g1/g1_23dof.xml").is_file())


@unittest.skipUnless(AVAILABLE, "MuJoCo and local unitree_mujoco G1 resources are required")
class MuJoCoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.directory = tempfile.TemporaryDirectory()
        cls.path = Path(cls.directory.name) / "model.pt"
        cfg, train = load_config("g1_ground")
        cfg.control.stiffness.hip = 123.0  # Prove the saved controller config is used.
        train.policy.actor_hidden_dims = [16, 8]
        train.policy.critic_hidden_dims = [16, 8]
        policy = ActorCritic(456, 456, 23, 4, **train.policy)
        for parameter in policy.actor.parameters():
            parameter.data.zero_()
        torch.save({"model_state_dict": policy.state_dict(), "task_name": "g1_ground", "iter": 500,
                    "joint_names": robot_description()[0], "env_cfg": cfg, "train_cfg": train}, cls.path)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def player(self):
        return MuJoCoPlayer(self.path, UNITREE_ROOT, action_scale=0.25)

    def test_named_motor_mapping_and_live_incremental_pd_controller(self):
        player = self.player()
        expected_slots = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16, 17, 18, 19, 22, 23, 24, 25, 26]
        self.assertEqual(player.motor_ids.tolist(), expected_slots)
        self.assertEqual(player.state.p_gains[0], 123)
        self.assertEqual(load_config("g1_ground")[0].control.stiffness.hip, 150)
        player.state.real_episode_length_buf.fill_(100)
        player.data.qpos[player.qpos_ids] += 0.1
        player.data.qvel[player.qvel_ids] = 0.2
        player._refresh()
        action = torch.full((1, 23), 0.1)
        torque = player.state.action_torques(action)[0]
        expected = player.state.p_gains * 0.025 - player.state.d_gains * 0.2
        expected = torch.maximum(torch.minimum(expected, player.state.torque_limits), -player.state.torque_limits)
        self.assertTrue(torch.allclose(torque, expected, atol=1e-5))
        player.step()
        extras = np.setdiff1d(np.arange(player.model.nu), player.motor_ids)
        np.testing.assert_array_equal(player.data.ctrl[extras], 0)
        self.assertAlmostEqual(player.data.time, 0.02)
        self.assertEqual(player.description()["assistance_force_n"], 0)

    def test_observation_frames_quaternion_and_settling_match_policy_contract(self):
        player = self.player()
        self.assertEqual(tuple(player.state.obs_buf.shape), (1, 456))
        self.assertEqual(player.state.obs_buf.count_nonzero(), 0)
        np.testing.assert_allclose(player.state.projected_gravity[0].numpy(), [-1, 0, 0], atol=1e-6)
        player.state.real_episode_length_buf.fill_(31)
        player.data.qvel[player.base_qvel + 3:player.base_qvel + 6] = [1, 2, 3]
        player._refresh()
        np.testing.assert_allclose(player.state.base_ang_vel[0].numpy(), [1, 2, 3], atol=1e-6)
        observation = player._observation()
        frame = observation[0, -76:].clone()
        self.assertTrue(torch.allclose(frame[:3], torch.tensor([0.25, 0.5, 0.75])))
        self.assertTrue(torch.allclose(frame[6:29], player.state.dof_pos[0]))
        self.assertTrue(torch.allclose(frame[29:52], player.state.dof_vel[0] * 0.05))
        self.assertEqual(frame[-1], 0.25)
        player._observation()
        self.assertTrue(torch.equal(player.state.obs_buf[0, -152:-76], frame))
        player.reset()
        for _ in range(30):
            player.step()
        self.assertEqual(player.state.obs_buf.count_nonzero(), 0)
        player.step()
        self.assertGreater(player.state.obs_buf[0, -76:].count_nonzero(), 0)
        self.assertEqual(player.state.obs_buf[0, -23:].count_nonzero(), 1)  # zero actions + rescaler

    def test_deterministic_rollout_torque_limits_and_reset(self):
        first, second = self.player(), self.player()
        for _ in range(60):
            first.step()
            second.step()
        np.testing.assert_allclose(first.data.qpos, second.data.qpos, atol=1e-12)
        self.assertTrue(torch.isfinite(first.state.obs_buf).all())
        self.assertTrue((first.state.torques.abs() <= first.state.torque_limits).all())
        first.reset()
        self.assertEqual(first.data.time, 0)
        self.assertEqual(first.state.obs_buf.count_nonzero(), 0)
        self.assertEqual(first.steps, 0)

    def test_wrong_task_or_joint_order_rejected(self):
        with self.assertRaisesRegex(ValueError, "does not match"):
            MuJoCoPlayer(self.path, UNITREE_ROOT, task_name="g1_ground_prone")
        checkpoint = torch.load(self.path, weights_only=False)
        checkpoint["joint_names"] = list(reversed(checkpoint["joint_names"]))
        bad_path = Path(self.directory.name) / "wrong_joints.pt"
        torch.save(checkpoint, bad_path)
        with self.assertRaisesRegex(ValueError, "joint order"):
            MuJoCoPlayer(bad_path, UNITREE_ROOT)

    def test_passive_simulation_does_not_call_actor_or_use_policy_steps(self):
        player = self.player()
        with patch.object(player.actor, "forward", wraps=player.actor.forward) as actor:
            for _ in range(40):
                player.step(run_policy=False)
            actor.assert_not_called()
            self.assertEqual(player.steps, 0)
            self.assertEqual(player.passive_steps, 40)
            self.assertAlmostEqual(player.data.time, 0.8)
            self.assertEqual(player.state.actions.count_nonzero(), 0)
            self.assertTrue(torch.isfinite(player.state.obs_buf).all())
            self.assertGreater(player.state.obs_buf.count_nonzero(), 0)
            player.step()
            actor.assert_called_once()
            self.assertEqual(player.steps, 1)
            self.assertAlmostEqual(player.statistics()["policy_time_s"], 0.02)
        player.reset()
        self.assertEqual(player.passive_steps, 0)
        self.assertEqual(player.steps, 0)

    def test_floor_contact_uses_configured_sliding_friction(self):
        player = self.player()
        for _ in range(40):
            player.step(run_policy=False)
        floor = player.model.geom("host_floor").id
        contacts = [contact for contact in player.data.contact if floor in (contact.geom1, contact.geom2)]
        self.assertGreater(len(contacts), 0)
        for contact in contacts:
            self.assertAlmostEqual(contact.friction[0], player.state.cfg.terrain.dynamic_friction)

    def test_viewer_enter_and_reset_gate_policy_without_consuming_episode(self):
        import glfw
        from scripts.mujoco_play import main

        for enter_key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER):
            with self.subTest(enter_key=enter_key):
                player = self.player()
                timeline = []

                class FakeViewer:
                    def __init__(self):
                        self.cam = SimpleNamespace(lookat=np.zeros(3))
                        self.ticks = 0

                    def __enter__(self):
                        return self

                    def __exit__(self, *args):
                        return False

                    def is_running(self):
                        return self.ticks < 40

                    def sync(self):
                        self.ticks += 1
                        timeline.append((self.ticks, actor.call_count))
                        if self.ticks in (5, 12):
                            self.callback(enter_key)
                        elif self.ticks == 8:
                            self.callback(glfw.KEY_R)

                viewer = FakeViewer()

                def launch(model, data, key_callback):
                    viewer.callback = key_callback
                    return viewer

                output = Path(self.directory.name) / f"key_{enter_key}.json"
                argv = ["mujoco_play.py", "--checkpoint_path", str(self.path), "--steps", "5", "--output", str(output)]
                with (patch("sys.argv", argv), patch("host_lab.mujoco_player.MuJoCoPlayer", return_value=player),
                      patch("mujoco.viewer.launch_passive", side_effect=launch), patch("scripts.mujoco_play.time.sleep"),
                      patch.object(player.actor, "forward", wraps=player.actor.forward) as actor,
                      redirect_stdout(io.StringIO())):
                    main()
                self.assertEqual(dict(timeline)[5], 0)  # No actor before first Enter.
                self.assertEqual(dict(timeline)[12], 3)  # No actor after R until another Enter.
                self.assertEqual(actor.call_count, 8)
                report = json.loads(output.read_text())
                self.assertTrue(report["wait_for_enter"])
                self.assertEqual(len(report["episodes"]), 1)
                self.assertEqual(report["episodes"][0]["steps"], 5)
                self.assertEqual(report["episodes"][0]["stop_reason"], "step_limit")
                self.assertEqual(report["episodes"][0]["passive_steps"], 4)


if __name__ == "__main__":
    unittest.main()
