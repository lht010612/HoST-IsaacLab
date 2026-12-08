"""Reward factors, signed contributions, and physical statistics for each rollout.

Accumulation stays on the simulation device. Only consume() transfers the final
statistics to CPU, once per PPO update. Measurements precede automatic resets.
"""

import torch


class RolloutDiagnostics:
    PHYSICAL_KEYS = (
        "Physics/head_above_feet_m", "Physics/base_height_m", "Physics/base_above_feet_m",
        "Physics/upright", "Physics/linear_speed_xy_mps", "Physics/angular_speed_xy_radps",
        "Physics/joint_speed_rms_radps", "Physics/torque_rms_nm", "Physics/torque_peak_nm",
        "Physics/action_delta_rms", "Physics/joint_limit_excess_rad", "Physics/above_height_gate_fraction",
        "Control/action_scale", "Control/pull_force_per_body_n", "Control/active_fraction",
    )

    def __init__(self, task):
        self.term_names = task.reward_names + task.constraint_names
        self.keys = [("TaskFactor/" if name in task.reward_names else "RewardTerm/") + name
                     for name in self.term_names] + list(self.PHYSICAL_KEYS)
        self.total = torch.zeros(len(self.keys), device=task.device)
        self.peak_index = self.keys.index("Physics/torque_peak_nm")
        self.reset()

    def reset(self):
        self.total.zero_()
        self.count = 0

    @torch.no_grad()
    def record(self, task):
        terms = [task.step_reward_terms[name].float().mean() for name in self.term_names]
        feet_height = task.rigid_body_states[:, task.feet_indices, 2].mean(dim=-1)
        head_height = task.rigid_body_states[:, task.head_indices, 2].mean(dim=-1)
        excess = (task.dof_pos_limits[:, 0] - task.dof_pos).clamp_min(0)
        excess += (task.dof_pos - task.dof_pos_limits[:, 1]).clamp_min(0)
        physical = [
            (head_height - feet_height).mean(), task.root_states[:, 2].mean(),
            (task.root_states[:, 2] - feet_height).mean(), (-task.projected_gravity[:, 2]).mean(),
            task.base_lin_vel[:, :2].norm(dim=-1).mean(), task.base_ang_vel[:, :2].norm(dim=-1).mean(),
            task.dof_vel.square().mean(dim=-1).sqrt().mean(), task.torques.square().mean(dim=-1).sqrt().mean(),
            task.torques.abs().amax(), (task.actions - task.last_actions).square().mean(dim=-1).sqrt().mean(),
            excess.sum(dim=-1).mean(),
            (task.root_states[:, 2] > task.cfg.rewards.target_base_height_phase3).float().mean(),
            task.action_rescale.mean(), task.force.mean(),
            task.control_active.float().mean(),
        ]
        values = torch.stack(terms + physical)
        previous_peak = self.total[self.peak_index].clone()
        self.total += values
        self.total[self.peak_index] = torch.maximum(previous_peak, values[self.peak_index])
        self.count += 1

    def consume(self):
        if self.count == 0:
            return {}
        values = self.total / self.count
        values[self.peak_index] = self.total[self.peak_index]
        result = dict(zip(self.keys, values.detach().cpu().tolist()))
        self.reset()
        return result


def format_diagnostics(metrics):
    """Compact, unit-labeled text for one update; every active term stays visible."""
    lines = []
    factors = [(key.split("/", 1)[1], value) for key, value in metrics.items() if key.startswith("TaskFactor/")]
    if factors:
        lines.append("  Task factor means (multiply per sample): " + ", ".join(f"{name}={value:.4f}" for name, value in factors))
    for group in ("regu", "style", "target"):
        terms = [(key.split("/", 1)[1], value) for key, value in metrics.items()
                 if key.startswith("RewardTerm/" + group + "_")]
        for offset in range(0, len(terms), 4):
            chunk = terms[offset:offset + 4]
            lines.append("  " + group + ": " + ", ".join(f"{name}={value:+.3e}" for name, value in chunk))
    labels = (
        ("head_above_feet", "Physics/head_above_feet_m", "m"),
        ("base_height", "Physics/base_height_m", "m"), ("upright", "Physics/upright", ""),
        ("v_xy", "Physics/linear_speed_xy_mps", "m/s"),
        ("omega_xy", "Physics/angular_speed_xy_radps", "rad/s"),
        ("joint_speed_rms", "Physics/joint_speed_rms_radps", "rad/s"),
        ("torque_rms", "Physics/torque_rms_nm", "Nm"),
        ("torque_peak", "Physics/torque_peak_nm", "Nm"),
        ("action_delta_rms", "Physics/action_delta_rms", ""),
        ("joint_limit_excess", "Physics/joint_limit_excess_rad", "rad"),
    )
    physical = [f"{name}={metrics[key]:.3f}{unit}" for name, key, unit in labels if key in metrics]
    for offset in range(0, len(physical), 4):
        lines.append("  Physics: " + ", ".join(physical[offset:offset + 4]))
    if "Control/action_scale" in metrics:
        lines.append(f"  Control: action_scale={metrics['Control/action_scale']:.3f}, "
                     f"pull_force={metrics['Control/pull_force_per_body_n']:.1f}N/body, "
                     f"active={metrics['Control/active_fraction']:.1%}")
    return "\n".join(lines)
