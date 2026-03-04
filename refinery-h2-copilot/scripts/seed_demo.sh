#!/usr/bin/env bash
set -euo pipefail

SIM_URL="${SIM_URL:-http://localhost:8001}"

curl -s -X POST "$SIM_URL/sim/start" \
  -H "Content-Type: application/json" \
  -d '{"duration_minutes":10080,"seed":42,"speed":120}' | jq
