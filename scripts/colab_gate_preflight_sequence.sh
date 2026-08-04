#!/usr/bin/env bash
# Colab gate preflight sequence (discovery first, preflight second).
# Run after extracting the corrective repo under /content/ and mounting Drive.
#
# Does not commit, push, or allocate GPU.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

GATE_ROOT="${PREFLIGHT_GATE_ROOT:-/content/drive/MyDrive/cse_phase2/airplane_5seed_random_probe_gate}"
PREFLIGHT_OUTPUT="${PREFLIGHT_OUTPUT_ROOT:-/content/drive/MyDrive/cse_phase2/preflight_v2}"
CIFAR_SOURCE="${PREFLIGHT_CIFAR_SOURCE:-/content/drive/MyDrive/cse_phase2/data/cifar-10-python.tar.gz}"
DISCOVERY_JSON="${PREFLIGHT_DISCOVERY_JSON:-$PREFLIGHT_OUTPUT/drive_gate_discovery.json}"
DISCOVERY_MD="${PREFLIGHT_DISCOVERY_MD:-$PREFLIGHT_OUTPUT/drive_gate_discovery.md}"

mkdir -p "$PREFLIGHT_OUTPUT"

echo "=== Step 0: confirm gate scientific directories ==="
test -d "$GATE_ROOT/results"
test -d "$GATE_ROOT/checkpoints"
JSON_COUNT="$(find "$GATE_ROOT/results" -maxdepth 1 -name '*.json' ! -name '*.json.complete' | wc -l | tr -d ' ')"
CKPT_COUNT="$(find "$GATE_ROOT/checkpoints" -maxdepth 1 -name '*.pt' | wc -l | tr -d ' ')"
echo "gate_root=$GATE_ROOT"
echo "results_json_count=$JSON_COUNT"
echo "checkpoint_count=$CKPT_COUNT"

echo "=== Step 1: drive gate discovery (read-only) ==="
if ! PYTHONPATH="$REPO_ROOT" python3 -c "import yaml" 2>/dev/null; then
  python3 -m pip install -q pyyaml
fi
PYTHONPATH="$REPO_ROOT" python3 scripts/inspect_drive_gate.py \
  --gate-root "$GATE_ROOT" \
  --report-json "$DISCOVERY_JSON" \
  --report-md "$DISCOVERY_MD"

echo "=== Step 2: review discovery counts ==="
PYTHONPATH="$REPO_ROOT" python3 - <<PY
import json
import sys
from pathlib import Path
report = json.loads(Path("$DISCOVERY_JSON").read_text(encoding="utf-8"))
sci = report["scientific_results"]
ckpt = report["scientific_checkpoints"]
print(f"found_results={sci['found_count']} expected={sci['expected_count']} complete={sci['complete']}")
print(f"found_checkpoints={ckpt['found_count']} expected={ckpt['expected_count']} complete={ckpt['complete']}")
if sci["found_count"] != 110 or not sci["complete"]:
    raise SystemExit("Discovery failed: expected exactly 110 scientific result JSONs")
if ckpt["found_count"] != 5 or not ckpt["complete"]:
    raise SystemExit("Discovery failed: expected exactly 5 baseline checkpoints")
print("discovery_gate_pass=OK")
PY

echo "=== Step 3: reference-backed CPU preflight (skip duplicate discovery) ==="
export PREFLIGHT_GATE_ROOT="$GATE_ROOT"
export PREFLIGHT_OUTPUT_ROOT="$PREFLIGHT_OUTPUT"
export PREFLIGHT_CIFAR_SOURCE="$CIFAR_SOURCE"
export PREFLIGHT_SKIP_DRIVE_DISCOVERY=1
bash scripts/cpu_preflight.sh

echo "=== Sequence complete ==="
