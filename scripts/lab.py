"""Train, play, or smoke-test a G1 HoST task on Isaac Lab 2.3."""

import argparse
import importlib.util
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    # Resolve local source checkouts before importing Isaac Lab. This also supports
    # relocated editable installations without modifying the user's Conda env.
    early = argparse.ArgumentParser(add_help=False)
    early.add_argument("--isaaclab-path", default=os.environ.get("ISAACLAB_PATH"))
    early_args, _ = early.parse_known_args()
    if early_args.isaaclab_path:
        checkout = Path(early_args.isaaclab_path).expanduser().resolve()
        if not (checkout / "source/isaaclab/isaaclab").is_dir():
            raise SystemExit("Invalid Isaac Lab source directory: " + str(checkout))
        for package in sorted((checkout / "source").iterdir()):
            if package.is_dir() and (package / package.name / "__init__.py").exists():
                sys.path.insert(0, str(package))
    try:
        from isaaclab.app import AppLauncher
    except ImportError as exc:
        raise SystemExit("Isaac Lab is not importable. Activate its Python environment and set ISAACLAB_PATH.\n" + str(exc)) from exc

    parser = argparse.ArgumentParser(description=__doc__, parents=[early])
    parser.add_argument("--mode", choices=("train", "play", "smoke"), default="train")
    parser.add_argument("--task", default="g1_ground", help="HoST task name, Gymnasium ID, or 'all' for smoke testing")
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--max_iterations", type=int, default=None)
    parser.add_argument("--run_name", default="lab")
    parser.add_argument("--checkpoint_path", default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, default=None,
                        help="Optional step limit for play (default: unlimited); smoke defaults to 128")
    parser.add_argument("--disable_randomization", action="store_true")
    parser.add_argument("--check_training", action="store_true", help="Smoke test: also run PPO updates and reload the checkpoint")
    parser.add_argument("--log_dir", default=None)
    parser.add_argument("--logger", choices=("tensorboard", "wandb"), default=None,
                        help="Defaults to the repository wandb_config.json")
    parser.add_argument("--wandb_project", default=None)
    parser.add_argument("--wandb_entity", default=None, help="W&B user or team; omit to use the logged-in default")
    parser.add_argument("--wandb_group", default=None, help="W&B run group; defaults to the HoST task name")
    parser.add_argument("--wandb_mode", choices=("online", "offline", "disabled"), default=None)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if (args.num_envs < 1 or (args.steps is not None and args.steps < 1)
            or (args.max_iterations is not None and args.max_iterations < 1)):
        parser.error("num_envs, steps, and max_iterations must be positive")
    if args.mode == "smoke" and args.steps is None:
        args.steps = 128
    if args.mode == "play" and not args.checkpoint_path:
        parser.error("play requires --checkpoint_path")
    from host_lab.logging_config import resolve_logging_config

    def logging_config(task):
        return resolve_logging_config(task, run_name=None if args.run_name == "lab" else args.run_name,
                                      backend=args.logger, project=args.wandb_project, entity=args.wandb_entity,
                                      group=args.wandb_group, mode=args.wandb_mode)

    selected_logging = logging_config(args.task)
    if selected_logging["backend"] == "wandb" and (args.mode == "train" or args.check_training):
        if importlib.util.find_spec("wandb") is None:
            parser.error("W&B is not installed in this Python environment. Run: python -m pip install wandb")
    from host_lab import TASKS

    reverse = {value: key for key, value in TASKS.items()}
    args.task = reverse.get(args.task, args.task)
    if args.task == "all" and args.mode != "smoke":
        parser.error("--task all is only supported for smoke testing")
    if args.task != "all" and args.task not in TASKS:
        parser.error("Unknown task: " + args.task)

    if args.mode == "train":
        from host_lab.config import load_config

        _, startup_train_cfg = load_config(args.task)
        updates = args.max_iterations or startup_train_cfg.runner.max_iterations
        print(f"[HoST] Training task={args.task}, envs={args.num_envs}, updates={updates}, headless={args.headless}", flush=True)
        print(f"[HoST] Logger: {selected_logging['backend']}" +
              (f" ({selected_logging['mode']}, {selected_logging['entity']}/{selected_logging['project']})"
               if selected_logging["backend"] == "wandb" else ""), flush=True)
        if args.headless:
            print("[HoST] Headless mode: training runs without a simulation window.", flush=True)
        if updates <= 2:
            print(f"[HoST] Short test: training will stop automatically after {updates} PPO updates. "
                  "Omit --max_iterations to use the full task schedule.", flush=True)

    if args.task == "all":
        # Isaac Sim owns process-global native state. Give each task a fresh app
        # rather than recreating SimulationContext repeatedly in one process.
        forwarded = sys.argv[1:]
        for task in TASKS:
            child_args = []
            index = 0
            while index < len(forwarded):
                if forwarded[index] == "--task":
                    child_args.extend(("--task", task))
                    index += 2
                elif forwarded[index].startswith("--task="):
                    child_args.append("--task=" + task)
                    index += 1
                else:
                    child_args.append(forwarded[index])
                    index += 1
            print("Checking " + task, flush=True)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), *child_args], check=True)
        return

    print("[HoST] Initializing Isaac Sim. The window may stay black while shaders compile, "
          "especially after a graphics driver update.", flush=True)
    app = AppLauncher(args).app
    try:
        import gymnasium as gym
        import torch

        from host_lab import register_tasks
        from host_lab.adapter import HoSTVecEnv
        from host_lab.config import load_config
        from host_lab.env_cfg import make_env_cfg
        from host_lab.runner import HoSTRunner

        register_tasks()
        tasks = list(TASKS) if args.task == "all" else [args.task]
        for task_name in tasks:
            env_cfg, train_cfg = load_config(task_name)
            logging_cfg = logging_config(task_name)
            cfg = make_env_cfg(task_name, args.num_envs, args.device, not args.disable_randomization, args.seed)
            print(f"[HoST] Creating {task_name}: {args.num_envs} environments; waiting for physics initialization.", flush=True)
            env = gym.make(TASKS[task_name], cfg=cfg)
            wrapper = HoSTVecEnv(env)
            try:
                if args.mode == "smoke":
                    obs, _ = wrapper.reset()
                    assert obs.shape == (args.num_envs, 456), obs.shape
                    for step in range(args.steps):
                        actions = torch.zeros(args.num_envs, 23, device=wrapper.device)
                        obs, _, rewards, dones, _ = wrapper.step(actions)
                        if obs.shape != (args.num_envs, 456) or rewards.shape != (args.num_envs, 4):
                            raise AssertionError((obs.shape, rewards.shape))
                        if not torch.isfinite(obs).all() or not torch.isfinite(rewards).all():
                            raise FloatingPointError(f"{task_name}: non-finite data at step {step}")
                        if step == args.steps // 2:
                            env.unwrapped._reset_idx(torch.arange(0, args.num_envs, 2, device=wrapper.device))
                    print(f"SMOKE PASS: {task_name}, {args.num_envs} envs, {args.steps} steps", flush=True)
                    if args.check_training:
                        log_dir = ROOT / "outputs/isaaclab/verification" / task_name
                        runner = HoSTRunner(wrapper, wrapper.base.task.cfg, train_cfg, log_dir, args.device, logging_cfg)
                        runner.learn(args.max_iterations or 2)
                        checkpoint = log_dir / f"model_{runner.iteration}.pt"
                        with torch.inference_mode():
                            expected = runner.policy()(wrapper.get_observations()).clone()
                            runner.load(checkpoint)
                            actual = runner.policy()(wrapper.get_observations())
                        if not torch.equal(expected, actual):
                            raise AssertionError("Checkpoint reload changed policy output")
                        print(f"TRAIN PASS: {task_name}, {runner.iteration} PPO updates and checkpoint reload", flush=True)
                else:
                    log_dir = args.log_dir or str(ROOT / "outputs/isaaclab" / task_name /
                                                  (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + args.run_name))
                    runner = HoSTRunner(wrapper, wrapper.base.task.cfg, train_cfg, log_dir, args.device, logging_cfg)
                    if args.checkpoint_path:
                        print(f"[HoST] Loading checkpoint: {args.checkpoint_path}", flush=True)
                        runner.load(args.checkpoint_path, optimizer=args.mode == "train")
                    if args.mode == "train":
                        runner.learn(args.max_iterations or train_cfg.runner.max_iterations)
                    else:
                        observation, _ = wrapper.reset()
                        policy = runner.policy()
                        limit = f"{args.steps} steps" if args.steps is not None else "no step limit"
                        print(f"[HoST] Playing {task_name} with {limit}. Ctrl+C or close the window to stop.", flush=True)
                        step = 0
                        try:
                            with torch.inference_mode():
                                while app.is_running() and (args.steps is None or step < args.steps):
                                    observation, _, _, _, _ = wrapper.step(policy(observation.to(args.device)))
                                    step += 1
                        except KeyboardInterrupt:
                            print("[HoST] Playback stopped.", flush=True)
            finally:
                wrapper.close()
    finally:
        app.close()


if __name__ == "__main__":
    main()
