#!/usr/bin/env bash
set -eo pipefail

host_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

usage() {
    printf 'Usage: %s [-l | -t | -p | -s | -m] [options]\n' "$0"
    printf '  -l, --list   List the five Isaac Lab task names and Gymnasium IDs.\n'
    printf '  -t, --train  Train with HoST multi-critic PPO.\n'
    printf '  -p, --play   Play a checkpoint (--checkpoint_path required).\n'
    printf '  -s, --smoke  Check simulation stepping (--task all checks all five).\n'
    printf '  -m, --mujoco Play a ground-task checkpoint in MuJoCo (--checkpoint_path required).\n'
    printf 'Use an Isaac Lab 2.3 Python environment. Optional variables:\n'
    printf '  HOST_PYTHON, ISAACLAB_PATH, ISAACSIM_PATH\n'
}

case "${1:-}" in
    -l|--list)
        exec "${HOST_PYTHON:-python3}" "$host_root/scripts/list_lab_tasks.py"
        ;;
    -h|--help|"")
        usage
        exit 0
        ;;
    -m|--mujoco)
        shift
        exec "${HOST_PYTHON:-python}" "$host_root/scripts/mujoco_play.py" "$@"
        ;;
    -t|--train) host_mode=train ;;
    -p|--play) host_mode=play ;;
    -s|--smoke) host_mode=smoke ;;
    *) usage >&2; exit 1 ;;
esac
shift

host_python="${HOST_PYTHON:-python}"
host_python_version="$("$host_python" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
if [[ "$host_python_version" != "3.11" ]]; then
    printf 'HoST with Isaac Sim 5.1 requires Python 3.11; selected interpreter: %s (Python %s).\n' "$host_python" "$host_python_version" >&2
    printf 'Activate the Isaac Lab environment first, for example: conda activate env_isaaclab\n' >&2
    printf 'Alternatively set HOST_PYTHON to its Python 3.11 executable.\n' >&2
    exit 1
fi

if [[ ! -d "${ISAACLAB_PATH:-}/source/isaaclab" ]]; then
    if [[ -d "$HOME/IsaacLab/source/isaaclab" ]]; then
        export ISAACLAB_PATH="$HOME/IsaacLab"
    else
        printf 'Set ISAACLAB_PATH to a valid Isaac Lab 2.3 checkout.\n' >&2
        exit 1
    fi
fi

# Set up binary Isaac Sim distributions only in this process, not in the user's
# environment files. Pip-based Isaac Sim installs need no extra setup.
host_sim_path="${ISAACSIM_PATH:-$ISAACLAB_PATH/_isaac_sim}"
if [[ -f "$host_sim_path/setup_conda_env.sh" ]]; then
    source "$host_sim_path/setup_conda_env.sh"
fi
exec "$host_python" "$host_root/scripts/lab.py" --mode "$host_mode" "$@"
