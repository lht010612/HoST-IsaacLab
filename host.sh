#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf 'Usage: %s -l | --list | -h | --help\n' "$0"
    printf '  -l, --list  List registered HoST tasks without starting Isaac Gym.\n'
    printf '  -h, --help  Show this help.\n'
}

if [[ $# -ne 1 ]]; then
    usage >&2
    exit 1
fi

case "$1" in
    -l|--list)
        host_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
        # Read registrations without importing Isaac Gym, PyTorch, or task modules.
        exec python3 - "$host_root/legged_gym/legged_gym/envs/__init__.py" <<'PY'
import ast
import sys
from pathlib import Path

registry_path = Path(sys.argv[1])
tree = ast.parse(registry_path.read_text(encoding="utf-8"))
tasks = []
for statement in tree.body:
    if not isinstance(statement, ast.Expr):
        continue
    call = statement.value
    if (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "task_registry"
        and call.func.attr == "register"
        and call.args
        and isinstance(call.args[0], ast.Constant)
        and isinstance(call.args[0].value, str)
    ):
        tasks.append(call.args[0].value)

print("Available tasks ({}):".format(len(tasks)))
for task in tasks:
    print("  " + task)
PY
        ;;
    -h|--help)
        usage
        ;;
    *)
        printf 'Unknown option: %s\n' "$1" >&2
        usage >&2
        exit 1
        ;;
esac
