"""Readable terminal summaries using the scalars already collected by the runner."""

from .diagnostics import format_diagnostics


WIDTH = 88
LABEL_WIDTH = 52


def _clock(seconds):
    seconds = max(0, int(seconds))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def format_iteration(iteration, target_iteration, metrics, elapsed, completed_iterations):
    """Format one update; elapsed/ETA refer to this learn() call, including resume."""
    lines = ["", "#" * WIDTH, f"Learning iteration {iteration}/{target_iteration}".center(WIDTH), ""]

    def row(label, value):
        lines.append(f"{label:>{LABEL_WIDTH}}: {value}")

    def section(title):
        lines.extend(["", f" {title} ".center(WIDTH, "-")])

    row("Computation", f"{metrics['Perf/fps']:.0f} steps/s")
    row("Collection time", f"{metrics['Perf/collection_time']:.3f}s")
    row("Learning time", f"{metrics['Perf/learning_time']:.3f}s")
    row("Mean action noise std", f"{metrics['Policy/mean_noise_std']:.4f}")
    row("Value loss", f"{metrics['Loss/value']:.4f}")
    row("Policy loss", f"{metrics['Loss/policy']:.4f}")
    row("Learning rate", f"{metrics['Loss/learning_rate']:.3e}")
    section("Reward groups (mean per step)")
    row("Mean step reward", f"{metrics['Train/reward']:+.6f}")
    for key, value in metrics.items():
        if key.startswith("Reward/"):
            row(key, f"{value:+.6f}")
    details = format_diagnostics(metrics, label_width=LABEL_WIDTH, width=WIDTH)
    if details:
        lines.append(details)
    section("Completed episodes (this rollout)")
    row("Episode/count", f"{metrics['Episode/count']:,}")
    if metrics["Episode/count"]:
        for key, value in metrics.items():
            if key.startswith("Episode/") and key != "Episode/count" and not key.startswith("Episode/rew_"):
                row(key, f"{value:.6f}")
    else:
        row("Episode statistics", "waiting for completed episodes")
    lines.extend(["", "-" * WIDTH])
    row("Total timesteps", f"{metrics['Train/total_env_steps']:,}")
    row("Iteration time", f"{metrics['Perf/iteration_time']:.2f}s")
    row("Time elapsed (session)", _clock(elapsed))
    remaining = max(0, target_iteration - iteration)
    row("ETA", _clock(elapsed / max(1, completed_iterations) * remaining))
    lines.append("#" * WIDTH)
    return "\n".join(lines)
