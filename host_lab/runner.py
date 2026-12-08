"""Training loop for the original HoST multi-critic PPO on an Isaac Lab adapter."""

import time
from pathlib import Path

import torch

from .logging import TrainingLogger
from .logging_config import resolve_logging_config
from .diagnostics import format_diagnostics

from .rl.algorithms import PPO
from .rl.modules import ActorCritic


class HoSTRunner:
    def __init__(self, env, env_cfg, train_cfg, log_dir, device, logging_cfg=None):
        self.env, self.device = env, device
        self.env_cfg, self.train_cfg = env_cfg, train_cfg
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.iteration = 0
        self.total_env_steps = 0
        self.logging_cfg = (dict(logging_cfg) if logging_cfg is not None
                            else resolve_logging_config(self.env.base.cfg.task_name))
        self.steps_per_env = train_cfg.runner.num_steps_per_env
        policy = ActorCritic(env.num_obs, env.num_obs, env.num_actions, env_cfg.rewards.num_reward_groups,
                             **train_cfg.policy).to(device)
        self.alg = PPO(policy, env_cfg.rewards.reward_group_weights, device=device, **train_cfg.algorithm)
        self.alg.init_storage(env.num_envs, self.steps_per_env, [env.num_obs], [None], [env.num_actions], env_cfg.rewards.num_reward_groups)

    def save(self, path):
        torch.save({"model_state_dict": self.alg.actor_critic.state_dict(), "optimizer_state_dict": self.alg.optimizer.state_dict(),
                    "iter": self.iteration, "total_env_steps": self.total_env_steps,
                    "task_name": self.env.base.cfg.task_name,
                    "joint_names": self.env.base.task.dof_names, "env_cfg": self.env_cfg, "train_cfg": self.train_cfg}, path)

    def load(self, path, optimizer=True):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        if checkpoint.get("joint_names", self.env.base.task.dof_names) != self.env.base.task.dof_names:
            raise ValueError("Checkpoint and environment joint order differ")
        self.alg.actor_critic.load_state_dict(checkpoint["model_state_dict"])
        if optimizer and "optimizer_state_dict" in checkpoint:
            self.alg.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.iteration = checkpoint.get("iter", 0)
        self.total_env_steps = checkpoint.get("total_env_steps", self.iteration * self.env.num_envs * self.steps_per_env)

    def learn(self, iterations):
        observation, _ = self.env.reset()
        if hasattr(self.env, "clear_diagnostics"):
            self.env.clear_diagnostics()
        if self.train_cfg.runner.get("init_at_random_ep_len", False):
            # As in the original runner, stagger timeouts while keeping the
            # real settling counter at zero for newly reset robots.
            self.env.episode_length_buf.random_(0, self.env.max_episode_length)
        observation = observation.to(self.device)
        print(f"[HoST] Starting {iterations} PPO updates. Logs: {self.log_dir.resolve()}", flush=True)
        config = {"env": self.env_cfg, "train": self.train_cfg, "logging": self.logging_cfg,
                  "runtime": {"task": self.env.base.cfg.task_name, "num_envs": self.env.num_envs,
                              "device": str(self.device), "start_iteration": self.iteration,
                              "requested_iterations": iterations, "steps_per_env": self.steps_per_env}}
        groups = self.env_cfg.rewards.reward_groups
        episode_returns = torch.zeros(self.env.num_envs, len(groups), device=self.device)
        episode_lengths = torch.zeros(self.env.num_envs, device=self.device)
        with TrainingLogger(self.log_dir, config, **self.logging_cfg) as logger:
            for _ in range(iterations):
                start = time.monotonic()
                reward_groups_total = torch.zeros(len(groups), device=self.device)
                completed_returns = torch.zeros(len(groups), device=self.device)
                completed_lengths = 0.0
                completed_count = 0
                episode_metrics = {}
                episode_weights = {}
                with torch.inference_mode():
                    for _step in range(self.steps_per_env):
                        actions = self.alg.act(observation, observation)
                        observation, _, rewards, dones, infos = self.env.step(actions)
                        observation = observation.to(self.device)
                        rewards, dones = rewards.to(self.device), dones.to(self.device)
                        if not torch.isfinite(observation).all() or not torch.isfinite(rewards).all():
                            raise FloatingPointError("Non-finite observation or reward during rollout")
                        self.alg.process_env_step(rewards, dones, infos)
                        reward_groups_total += rewards.mean(dim=0)
                        episode_returns += rewards
                        episode_lengths += 1
                        done_ids = dones.nonzero(as_tuple=False).flatten()
                        count = done_ids.numel()
                        if count:
                            completed_returns += episode_returns[done_ids].sum(dim=0)
                            completed_lengths += episode_lengths[done_ids].sum().item()
                            completed_count += count
                            episode_returns[done_ids] = 0
                            episode_lengths[done_ids] = 0
                            for key, value in infos.get("episode", {}).items():
                                metric = "Episode/" + key
                                scalar = torch.as_tensor(value).float().mean().item()
                                episode_metrics[metric] = episode_metrics.get(metric, 0.0) + scalar * count
                                episode_weights[metric] = episode_weights.get(metric, 0) + count
                    self.alg.compute_returns(observation)
                collection_time = time.monotonic() - start
                update_start = time.monotonic()
                value_loss, policy_loss = self.alg.update()
                learning_time = time.monotonic() - update_start
                self.iteration += 1
                self.total_env_steps += self.steps_per_env * self.env.num_envs
                if not all(torch.isfinite(parameter).all() for parameter in self.alg.actor_critic.parameters()):
                    raise FloatingPointError("Non-finite network weights after PPO update")
                group_means = (reward_groups_total / self.steps_per_env).tolist()
                mean_reward = sum(group_means)
                duration = collection_time + learning_time
                metrics = {"Loss/value": value_loss, "Loss/policy": policy_loss,
                           "Loss/learning_rate": self.alg.learning_rate,
                           "Train/reward": mean_reward, "Train/total_env_steps": self.total_env_steps,
                           "Policy/mean_noise_std": self.alg.actor_critic.std.detach().mean().item(),
                           "Perf/collection_time": collection_time, "Perf/learning_time": learning_time,
                           "Perf/iteration_time": duration,
                           "Perf/fps": self.steps_per_env * self.env.num_envs / max(duration, 1e-9),
                           "Episode/count": completed_count}
                metrics.update({"Reward/" + group: value for group, value in zip(groups, group_means)})
                if hasattr(self.env, "consume_diagnostics"):
                    metrics.update(self.env.consume_diagnostics())
                metrics.update({key: value / episode_weights[key] for key, value in episode_metrics.items()})
                if completed_count:
                    metrics["Episode/return"] = completed_returns.sum().item() / completed_count
                    metrics["Episode/length"] = completed_lengths / completed_count
                    metrics.update({"Episode/return_" + group: value / completed_count
                                    for group, value in zip(groups, completed_returns.tolist())})
                logger.log(self.iteration, metrics)
                print(f"Iteration {self.iteration}: reward={mean_reward:.4f}, "
                      f"value_loss={value_loss:.4f}, policy_loss={policy_loss:.4f}, time={time.monotonic() - start:.2f}s", flush=True)
                print("  Reward groups: " + ", ".join(f"{group}={value:+.4f}" for group, value in zip(groups, group_means)), flush=True)
                details = format_diagnostics(metrics)
                if details:
                    print(details, flush=True)
                if self.iteration % self.train_cfg.runner.save_interval == 0:
                    self.save(self.log_dir / f"model_{self.iteration}.pt")
            checkpoint_path = self.log_dir / f"model_{self.iteration}.pt"
            self.save(checkpoint_path)
            print(f"[HoST] Training complete. Checkpoint saved: {checkpoint_path.resolve()}", flush=True)

    def policy(self):
        self.alg.actor_critic.eval()
        return self.alg.actor_critic.act_inference
