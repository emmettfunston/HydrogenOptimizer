#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

for pkg in packages/common packages/simulator packages/copilot packages/training; do
  (cd "$pkg" && uv sync)
done

echo "Bootstrap complete."
