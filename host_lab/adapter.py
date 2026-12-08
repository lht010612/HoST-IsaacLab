"""Translate Isaac Lab's Gymnasium outputs to HoST's multi-reward VecEnv API."""

import torch


class HoSTVecEnv:
    def __init__(self, env):
        self.env = env
        self.base = env.unwrapped
        self.num_envs = self.base.num_envs
        self.num_obs = self.base.task.num_obs
        self.num_privileged_obs = None
        self.num_actions = self.base.task.num_actions
        self.max_episode_length = self.base.max_episode_length
        self.device = self.base.device
        self._obs = None

    @property
    def episode_length_buf(self):
        return self.base.episode_length_buf

    def reset(self):
        observation, _ = self.env.reset()
        self._obs = observation["policy"]
        return self._obs, None

    def get_observations(self):
        if self._obs is None:
            self.reset()
        return self._obs

    def get_privileged_observations(self):
        return None

    def step(self, actions):
        observation, _, terminated, truncated, extras = self.env.step(actions)
        self._obs = observation["policy"]
        infos = dict(extras)
        # Bootstrap only pure timeouts, never a simultaneous physical failure.
        infos["time_outs"] = truncated & ~terminated
        return self._obs, None, self.base.group_rewards.clone(), terminated | truncated, infos

    def close(self):
        self.env.close()

    def clear_diagnostics(self):
        self.base.task.diagnostics.reset()

    def consume_diagnostics(self):
        return self.base.task.diagnostics.consume()
