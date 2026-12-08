"""Check reward decomposition identities and physical units, without a simulator."""

import math
import unittest

import torch

from host_lab import TASKS
from host_lab.diagnostics import format_diagnostics
from host_lab.state import make_state
from test_host_lab import standing_state


class DiagnosticTests(unittest.TestCase):
    def test_all_task_groups_match_captured_contributions(self):
        for name in TASKS:
            with self.subTest(task=name):
                state = make_state(name, 3, randomize=False)
                standing_state(state)
                state.action_torques(torch.zeros(3, 23))
                rewards = state.rewards()
                factors = torch.stack([state.step_reward_terms[key].reshape(3) for key in state.reward_names])
                self.assertTrue(torch.allclose(factors.prod(dim=0).float(), rewards[:, 0], atol=1e-6))
                for group_index, group in enumerate(state.reward_groups[1:], start=1):
                    terms = [value.reshape(3).float() for key, value in state.step_reward_terms.items()
                             if key.startswith(group + "_")]
                    expected = torch.stack(terms).sum(dim=0)
                    self.assertTrue(torch.allclose(expected, rewards[:, group_index], atol=1e-5))
                captured = state.diagnostics.consume()
                self.assertTrue(all(math.isfinite(value) for value in captured.values()))
                for group_index, group in enumerate(state.reward_groups[1:], start=1):
                    contribution = sum(value for key, value in captured.items() if key.startswith("RewardTerm/" + group + "_"))
                    self.assertAlmostEqual(contribution, rewards[:, group_index].mean().item(), places=5)

    def test_physical_statistics_keep_pre_reset_samples_and_peak(self):
        state = make_state("g1_ground", 2, randomize=False)
        standing_state(state)
        state.base_lin_vel[:] = torch.tensor([3., 4., 0.])
        state.base_ang_vel[:] = torch.tensor([0., 2., 0.])
        state.dof_vel[:] = 6
        state.torques[:] = 10
        state.actions[:] = 0.5
        state.last_actions[:] = 0
        expected_head = (state.rigid_body_states[:, state.head_indices, 2].mean(dim=-1)
                         - state.rigid_body_states[:, state.feet_indices, 2].mean(dim=-1)).mean().item()
        state.rewards()
        state.reset(torch.tensor([0]))
        state.torques[:] = 2
        state.rewards()
        metrics = state.diagnostics.consume()
        self.assertAlmostEqual(metrics["Physics/head_above_feet_m"], expected_head, places=5)
        self.assertEqual(metrics["Physics/linear_speed_xy_mps"], 5)
        self.assertEqual(metrics["Physics/angular_speed_xy_radps"], 2)
        self.assertEqual(metrics["Physics/joint_speed_rms_radps"], 6)
        self.assertEqual(metrics["Physics/torque_rms_nm"], 6)
        self.assertEqual(metrics["Physics/torque_peak_nm"], 10)
        self.assertEqual(metrics["Physics/upright"], 1)
        self.assertEqual(state.diagnostics.consume(), {})
        text = format_diagnostics(metrics)
        self.assertIn("Task factors", text)
        self.assertIn("regu_action_rate", text)
        self.assertRegex(text, r"Physics/torque_peak\s*: 10\.000000 Nm")

    def test_diagnostics_do_not_consume_rng_or_change_reward_state(self):
        state = make_state("g1_ground", 2, randomize=False)
        standing_state(state)
        rewards = state.rewards()
        previous = {key: value.clone() for key, value in state.episode_sums.items()}
        rng_state = torch.get_rng_state().clone()
        state.diagnostics.record(state)
        state.diagnostics.consume()
        self.assertTrue(torch.equal(rng_state, torch.get_rng_state()))
        self.assertTrue(torch.equal(rewards, state.rew_buf))
        for key, value in previous.items():
            self.assertTrue(torch.equal(value, state.episode_sums[key]))

    def test_control_fraction_uses_the_action_phase_before_counter_increment(self):
        state = make_state("g1_ground", 2, randomize=False)
        standing_state(state)
        state.real_episode_length_buf[:] = int(state.unactuated_time)
        state.action_torques(torch.zeros(2, 23))
        state.real_episode_length_buf += 1
        state.rewards()
        self.assertEqual(state.diagnostics.consume()["Control/active_fraction"], 0)
        state.action_torques(torch.zeros(2, 23))
        state.rewards()
        self.assertEqual(state.diagnostics.consume()["Control/active_fraction"], 1)
