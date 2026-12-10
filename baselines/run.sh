#!/bin/bash
# Evaluate baselines with the current environment's Python.
set -euo pipefail
PKG="$(cd "$(dirname "$0")" && pwd)"
exec python "$PKG/eval.py" "$@"
