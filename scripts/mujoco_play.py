"""Play a HoST ground-task checkpoint in MuJoCo using local Unitree model resources."""

import argparse
from contextlib import nullcontext
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint_path", type=Path, required=True)
    parser.add_argument("--task", choices=("g1_ground", "g1_ground_prone"), default=None,
                        help="Inferred from checkpoint metadata when available")
    parser.add_argument("--unitree_mujoco_path", type=Path,
                        default=Path(os.environ.get("UNITREE_MUJOCO_PATH", str(Path.home() / "unitree_mujoco"))))
    parser.add_argument("--action_scale", type=float, default=0.25,
                        help="Match Control/action_scale of the policy; early checkpoints often need 1.0")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--steps", type=int, default=None, help="Policy steps per episode; defaults to the task episode length")
    parser.add_argument("--headless", action="store_true", help="Run without a window and start the policy automatically")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON summary output path")
    args = parser.parse_args()
    if args.episodes < 1 or (args.steps is not None and args.steps < 1):
        parser.error("episodes and steps must be positive")
    from host_lab.mujoco_player import MuJoCoPlayer
    import torch

    torch.set_num_threads(1)
    try:
        player = MuJoCoPlayer(args.checkpoint_path, args.unitree_mujoco_path, args.task, args.action_scale, args.seed)
    except (ImportError, FileNotFoundError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(1, str(exc) + "\n")
    steps = args.steps or player.state.max_episode_length
    output = args.output or (ROOT / "outputs/mujoco" / player.task_name /
                             datetime.now().strftime("%Y%m%d_%H%M%S_%f") / "summary.json")
    print(f"[HoST/MuJoCo] Task: {player.task_name}; checkpoint iteration: {player.checkpoint_iteration}", flush=True)
    print(f"[HoST/MuJoCo] Model: {player.model_path}", flush=True)
    print(f"[HoST/MuJoCo] Observations: 456 (6 x 76); actions: 23; motor slots: {player.model.nu}", flush=True)
    print(f"[HoST/MuJoCo] Physics: {1/player.model.opt.timestep:.0f} Hz; policy: {1/player.state.dt:.0f} Hz; "
          f"action scale: {player.action_scale}; assistance: 0 N", flush=True)
    if not args.headless:
        print("[HoST/MuJoCo] GUI: Enter starts the policy; R resets and waits again. "
              "Focus the simulation window to use these keys.", flush=True)
    reset_requested = threading.Event()
    start_requested = threading.Event()
    enter_keys = ()

    def key_callback(keycode):
        if keycode in (ord("r"), ord("R")):
            reset_requested.set()
        elif keycode in enter_keys:
            start_requested.set()

    report = {**player.description(), "requested_episodes": args.episodes, "steps_per_episode": steps,
              "wait_for_enter": not args.headless,
              "episodes": []}
    try:
        context = nullcontext(None)
        if not args.headless:
            import glfw
            import mujoco.viewer
            enter_keys = (glfw.KEY_ENTER, glfw.KEY_KP_ENTER)
            context = mujoco.viewer.launch_passive(player.model, player.data, key_callback=key_callback)
        with context as viewer:
            if viewer is not None:
                viewer.cam.lookat[:] = [0, 0, 0.35]
                viewer.cam.distance = 2.7
                viewer.cam.azimuth = 130
                viewer.cam.elevation = -20
            for episode in range(1, args.episodes + 1):
                if viewer is not None and not viewer.is_running():
                    break
                player.reset()
                reset_requested.clear()
                start_requested.clear()
                policy_enabled = args.headless
                if not policy_enabled:
                    print(f"[Episode {episode}/{args.episodes}] Waiting for Enter in the simulation window "
                          "(gravity and joint damping only).", flush=True)
                reason = "step_limit"
                while player.steps < steps:
                    start = time.monotonic()
                    if viewer is not None and not viewer.is_running():
                        reason = "window_closed"
                        break
                    if reset_requested.is_set():
                        player.reset()
                        reset_requested.clear()
                        start_requested.clear()
                        policy_enabled = args.headless
                        print(f"[Episode {episode}/{args.episodes}] Reset. Waiting for Enter "
                              "in the simulation window.", flush=True)
                    if start_requested.is_set():
                        start_requested.clear()
                        if not policy_enabled:
                            policy_enabled = True
                            print(f"[Episode {episode}/{args.episodes}] Policy enabled.", flush=True)
                    stats = player.step(run_policy=policy_enabled)
                    if policy_enabled and (player.steps % 50 == 1 or player.steps == steps):
                        print(f"[Episode {episode}/{args.episodes}] step={player.steps}/{steps} "
                              f"base_height={stats['base_height_m']:.3f}m upright={stats['upright']:.3f}", flush=True)
                    if viewer is not None:
                        viewer.sync()
                        time.sleep(max(0, player.state.dt - (time.monotonic() - start)))
                report["episodes"].append({"episode": episode, "stop_reason": reason, **player.statistics()})
                if reason == "window_closed":
                    break
    except KeyboardInterrupt:
        report["interrupted"] = True
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n")
        print("[HoST/MuJoCo] Summary: " + str(output.resolve()), flush=True)


if __name__ == "__main__":
    main()
