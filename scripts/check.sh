#!/bin/bash
# Five-minute check of the whole kit on CPU: unit tests, then weaver end to end on synthetic data.
# Run after every change to networks/, kd4dataset_transfer/ or the registry, and before launching jobs.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run pytest -q -m "not e2e"
uv run pytest -q -m e2e
echo "CHECK OK"
