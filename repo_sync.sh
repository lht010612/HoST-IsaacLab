#!/usr/bin/env bash
set -euo pipefail
host_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${HOST_SYNC_PYTHON:-python3}" "$host_root/scripts/repo_sync.py" "$@"
