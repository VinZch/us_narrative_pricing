#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec "${PYTHON:-.venv-cpu/bin/python}" -u src/verify_rebuild_outputs.py "$@"
