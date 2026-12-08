"""Verify scalar values, W&B lifecycle, and optional dependency behavior on CPU."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from host_lab.config import load_config
from host_lab.logging import TrainingLogger
from host_lab.runner import HoSTRunner


def wandb_stub():
    run = Mock(id="test-run", dir="offline-files", url=None)
    return SimpleNamespace(init=Mock(return_value=run)), run


class TinyEnv:
    """Two vectorized episodes with known returns and different termination times."""
    num_envs = 2
    num_obs = 12
    num_actions = 3
    max_episode_length = 20

    def __init__(self):
        self.base = SimpleNamespace(cfg=SimpleNamespace(task_name="g1_ground"),
                                    task=SimpleNamespace(dof_names=["joint_0", "joint_1", "joint_2"]))
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)
        self.steps = 0

    def reset(self):
        self.steps = 0
        return torch.zeros(2, 12), None

    def step(self, actions):
        self.steps += 1
        dones = torch.tensor([self.steps % 2 == 0, self.steps % 3 == 0])
        return (torch.randn(2, 12), None, torch.tensor([[1., 2., 3., 4.]]).repeat(2, 1),
                dones, {"episode": {"force": torch.tensor(5.)}})


class LoggingTests(unittest.TestCase):
    def test_tensorboard_does_not_require_wandb(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict("sys.modules", {"wandb": None}):
            with TrainingLogger(directory, {"seed": 4}) as logger:
                logger.log(3, {"Loss/value": 1.25, "Reward/task": 2.0})
            events = EventAccumulator(directory).Reload()
            scalar = events.Scalars("Loss/value")[0]
            self.assertEqual(scalar.step, 3)
            self.assertEqual(scalar.value, 1.25)
            self.assertEqual(json.loads((Path(directory) / "configuration.json").read_text()), {"seed": 4})
            record = json.loads((Path(directory) / "metrics.jsonl").read_text())
            self.assertEqual(record["Iteration"], 3)
            self.assertEqual(record["Loss/value"], 1.25)

    def test_wandb_config_metrics_and_failed_run_are_finalized(self):
        wandb, run = wandb_stub()
        with tempfile.TemporaryDirectory() as directory, patch.dict("sys.modules", {"wandb": wandb}):
            with self.assertRaisesRegex(RuntimeError, "training failed"):
                with TrainingLogger(directory, {"seed": 7}, backend="wandb", project="test-project",
                                    entity="test-team", name="trial", mode="offline") as logger:
                    logger.log(4, {"Train/reward": 2.5})
                    raise RuntimeError("training failed")
            kwargs = wandb.init.call_args.kwargs
            self.assertEqual(kwargs["project"], "test-project")
            self.assertEqual(kwargs["entity"], "test-team")
            self.assertEqual(kwargs["mode"], "offline")
            self.assertEqual(kwargs["config"], {"seed": 7})
            run.define_metric.assert_any_call("*", step_metric="Iteration")
            run.log.assert_called_once_with({"Train/reward": 2.5, "Iteration": 4}, step=4)
            run.finish.assert_called_once_with(exit_code=1)

    def test_missing_optional_dependency_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict("sys.modules", {"wandb": None}):
            with self.assertRaisesRegex(RuntimeError, "python -m pip install wandb"):
                TrainingLogger(directory, {}, backend="wandb")

    def test_runner_logs_known_group_rewards_episode_returns_and_resume_steps(self):
        wandb, run = wandb_stub()
        env_cfg, train_cfg = load_config("g1_ground")
        train_cfg.policy.actor_hidden_dims = [16, 8]
        train_cfg.policy.critic_hidden_dims = [16, 8]
        train_cfg.runner.num_steps_per_env = 4
        train_cfg.runner.init_at_random_ep_len = False
        train_cfg.algorithm.num_learning_epochs = 1
        train_cfg.algorithm.num_mini_batches = 2
        with tempfile.TemporaryDirectory() as directory, patch.dict("sys.modules", {"wandb": wandb}):
            runner = HoSTRunner(TinyEnv(), env_cfg, train_cfg, directory, "cpu",
                                {"backend": "wandb", "project": "test", "mode": "offline"})
            runner.learn(1)
            metrics = run.log.call_args.args[0]
            self.assertEqual(metrics["Iteration"], 1)
            self.assertEqual(metrics["Train/reward"], 10)
            self.assertEqual(metrics["Reward/task"], 1)
            self.assertEqual(metrics["Reward/regu"], 2)
            self.assertEqual(metrics["Reward/style"], 3)
            self.assertEqual(metrics["Reward/target"], 4)
            self.assertEqual(metrics["Episode/count"], 3)
            self.assertAlmostEqual(metrics["Episode/return"], 70 / 3)
            self.assertAlmostEqual(metrics["Episode/length"], 7 / 3)
            self.assertEqual(metrics["Episode/force"], 5)
            self.assertEqual(metrics["Train/total_env_steps"], 8)
            self.assertGreater(metrics["Perf/fps"], 0)
            run.finish.assert_called_once_with(exit_code=0)
            runner.total_env_steps = 0
            runner.load(Path(directory) / "model_1.pt")
            self.assertEqual(runner.total_env_steps, 8)
            runner.learn(1)
            resumed = run.log.call_args.args[0]
            self.assertEqual(resumed["Iteration"], 2)
            self.assertEqual(resumed["Train/total_env_steps"], 16)
            self.assertEqual(wandb.init.call_args.kwargs["config"]["runtime"]["start_iteration"], 1)
