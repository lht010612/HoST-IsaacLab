"""TensorBoard and optional Weights & Biases scalar logging."""

import json
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

from .logging_config import plain_config


class TrainingLogger:
    def __init__(self, log_dir, config, backend="tensorboard", *, project="host-isaaclab",
                 entity=None, name=None, group=None, mode="online"):
        if backend not in ("tensorboard", "wandb"):
            raise ValueError("Unknown logger: " + backend)
        self.log_dir = Path(log_dir).resolve()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(str(self.log_dir))
        self.run = None
        self._buffer = {}
        self._metrics_file = (self.log_dir / "metrics.jsonl").open("a", encoding="utf-8")
        try:
            # Store precisely the same JSON-safe configuration locally and on W&B.
            config = json.loads(json.dumps(plain_config(config)))
            (self.log_dir / "configuration.json").write_text(json.dumps(config, indent=2))
            if backend == "wandb":
                try:
                    import wandb
                except ImportError as exc:
                    raise RuntimeError("W&B logging requires wandb in the training environment. "
                                       "Install it with: python -m pip install wandb") from exc
                self.run = wandb.init(project=project, entity=entity, name=name or self.log_dir.name,
                                      group=group, job_type="train", mode=mode,
                                      dir=str(self.log_dir), config=config)
                self.run.define_metric("Iteration")
                self.run.define_metric("*", step_metric="Iteration")
                print(f"[HoST] W&B logging: project={project}, mode={mode}, run_id={self.run.id}", flush=True)
                if mode == "online" and self.run.url:
                    print(f"[HoST] W&B dashboard: {self.run.url}", flush=True)
                elif mode == "offline":
                    print(f"[HoST] W&B offline files: {self.run.dir}", flush=True)
        except BaseException:
            self.close(exit_code=1)
            raise

    def log(self, iteration, metrics):
        for key, value in metrics.items():
            self.writer.add_scalar(key, value, iteration)
        if self.run is not None:
            self.run.log({**metrics, "Iteration": iteration}, step=iteration)
        self._metrics_file.write(json.dumps({**metrics, "Iteration": iteration}) + "\n")
        self._metrics_file.flush()

    def add_scalar(self, key, value, step):
        """Compatibility with the original Isaac Gym runner's SummaryWriter calls."""
        self.writer.add_scalar(key, value, step)
        if self.run is not None:
            self._buffer[key] = value.item() if hasattr(value, "item") else value

    def log_buffered(self, iteration):
        if self.run is not None:
            self.run.log({**self._buffer, "Iteration": iteration}, step=iteration)
        self._buffer.clear()

    def close(self, exit_code=0):
        try:
            if self.run is not None:
                run, self.run = self.run, None
                run.finish(exit_code=exit_code)
        finally:
            try:
                self.writer.close()
            finally:
                self._metrics_file.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close(exit_code=0 if exc_type is None else 1)
