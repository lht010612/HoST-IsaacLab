"""List migrated task names without importing a simulator."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from host_lab import TASKS

print("Isaac Lab tasks ({}):".format(len(TASKS)))
for name, task_id in TASKS.items():
    print("  {:<20} {}".format(name, task_id))
