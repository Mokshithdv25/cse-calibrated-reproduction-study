#!/usr/bin/env bash
# CPU preflight for corrective CSE publication pipeline.
# Bootstraps Python 3.11 (uv), inspects the Drive gate read-only, then runs
# reference-backed validation, tiny recalibrated bundle, and production validator.
#
# Does NOT write into original results/ or checkpoints/ directories.
# Does NOT claim the gate root was historically pristine.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

GATE_ROOT="${PREFLIGHT_GATE_ROOT:-}"
ORIGINAL_110_ROOT="${PREFLIGHT_REFERENCE_RESULTS:-}"
CHECKPOINT_ROOT="${PREFLIGHT_CHECKPOINT_ROOT:-}"
PREFLIGHT_OUTPUT="${PREFLIGHT_OUTPUT_ROOT:-$REPO_ROOT/output/preflight_v2}"
TINY_OUTPUT="${PREFLIGHT_TINY_OUTPUT:-$PREFLIGHT_OUTPUT/tiny_bundle}"
CHECKPOINT_OUTPUT="${PREFLIGHT_CHECKPOINT_OUTPUT:-$PREFLIGHT_OUTPUT/tiny_checkpoints}"
CORRECTIVE_DRY_OUTPUT="${PREFLIGHT_CORRECTIVE_DRY_OUTPUT:-$PREFLIGHT_OUTPUT/corrective_dry_run}"
VALIDATION_STDOUT="${PREFLIGHT_VALIDATION_JSON:-$PREFLIGHT_OUTPUT/validator_stdout.json}"
DISCOVERY_JSON="${PREFLIGHT_DISCOVERY_JSON:-$PREFLIGHT_OUTPUT/drive_gate_discovery.json}"
DISCOVERY_MD="${PREFLIGHT_DISCOVERY_MD:-$PREFLIGHT_OUTPUT/drive_gate_discovery.md}"
PREFLIGHT_LOG="${PREFLIGHT_LOG:-$PREFLIGHT_OUTPUT/preflight_reference_run.log}"
PREFLIGHT_INSTRUMENTATION_GIT_COMMIT="${PREFLIGHT_INSTRUMENTATION_GIT_COMMIT:-3af6015c430dd35de232641f84d8e21b071a9e4f}"
export PREFLIGHT_INSTRUMENTATION_GIT_COMMIT
DATA_ROOT="${PREFLIGHT_DATA_ROOT:-$REPO_ROOT/data}"
CIFAR_SOURCE="${PREFLIGHT_CIFAR_SOURCE:-}"
GATE_CONFIG="${PREFLIGHT_GATE_CONFIG:-publication_experiments/configs/resnet18_airplane_five_seed_gate.yaml}"

mkdir -p "$PREFLIGHT_OUTPUT"
exec > >(tee "$PREFLIGHT_LOG") 2>&1
echo "=== CPU preflight log: $PREFLIGHT_LOG ==="
echo "=== CPU preflight: $REPO_ROOT ==="

if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
fi
export PATH="${HOME}/.local/bin:${PATH}"
if ! command -v uv >/dev/null 2>&1; then
  echo "FATAL: uv not available" >&2
  exit 1
fi

uv python install 3.11
echo "uv Python 3.11: $(uv python find 3.11)"
VENV_DIR="$REPO_ROOT/.venv-preflight-311"
uv venv --python 3.11 "$VENV_DIR" --clear
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
PY="$VENV_DIR/bin/python"

echo "--- Interpreter and dependency versions ---"
"$PY" --version
uv pip install --python "$PY" -e ".[dev]"
"$PY" -m pip list 2>/dev/null || uv pip list --python "$PY"
"$PY" - <<'PY'
import importlib.metadata as md
import platform
import sys
import torch
import torchvision
print("platform:", platform.platform())
print("python:", sys.version.replace("\n", " "))
print("torch:", torch.__version__)
print("torchvision:", torchvision.__version__)
print("numpy:", md.version("numpy"))
print("scipy:", md.version("scipy"))
print("scikit-learn:", md.version("scikit-learn"))
print("pytest:", md.version("pytest"))
print("pyflakes:", md.version("pyflakes"))
PY

mkdir -p "$DATA_ROOT"
if [[ ! -f "$DATA_ROOT/cifar-10-python.tar.gz" ]]; then
  for candidate in \
    "$CIFAR_SOURCE" \
    "$HOME/Documents/CSE/data/cifar-10-python.tar.gz" \
    "/content/drive/MyDrive/cse_phase2/data/cifar-10-python.tar.gz" \
    "/content/drive/MyDrive/CSE/data/cifar-10-python.tar.gz"; do
    if [[ -n "$candidate" && -f "$candidate" ]]; then
      cp "$candidate" "$DATA_ROOT/cifar-10-python.tar.gz"
      echo "Copied CIFAR archive from $candidate"
      break
    fi
  done
fi
if [[ ! -f "$DATA_ROOT/cifar-10-python.tar.gz" ]]; then
  echo "FATAL: missing CIFAR archive in $DATA_ROOT" >&2
  exit 1
fi
if [[ ! -d "$DATA_ROOT/cifar-10-batches-py" ]]; then
  tar -xzf "$DATA_ROOT/cifar-10-python.tar.gz" -C "$DATA_ROOT"
fi

echo "--- pyflakes ---"
"$PY" -m pyflakes publication_experiments/scripts cse experiments scripts/inspect_drive_gate.py

echo "--- pytest ---"
PYTHONPATH="$REPO_ROOT" "$PY" -m pytest -q -p no:cacheprovider

echo "--- corrective grid count ---"
PYTHONPATH="$REPO_ROOT/publication_experiments/scripts" "$PY" - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, str(Path("publication_experiments/scripts")))
from common import build_grid, load_config
config = load_config(Path("publication_experiments/configs/resnet18_airplane_five_seed_gate.yaml"))
grid = build_grid(config)
recal = [s for s in grid if s.recalibration_mode != "none"]
print(f"full_grid={len(grid)} recalibration_proof={len(recal)}")
if len(recal) != 55:
    raise SystemExit(f"Expected 55 recalibration-proof cells, got {len(recal)}")
PY

if [[ -z "$GATE_ROOT" && -n "$ORIGINAL_110_ROOT" ]]; then
  GATE_ROOT="$(dirname "$ORIGINAL_110_ROOT")"
fi

if [[ -n "$GATE_ROOT" ]]; then
  if [[ ! -d "$GATE_ROOT" ]]; then
    echo "FATAL: PREFLIGHT_GATE_ROOT not found: $GATE_ROOT" >&2
    exit 1
  fi
  if [[ -z "$ORIGINAL_110_ROOT" ]]; then
    ORIGINAL_110_ROOT="$GATE_ROOT/results"
  fi
  if [[ -z "$CHECKPOINT_ROOT" ]]; then
    CHECKPOINT_ROOT="$GATE_ROOT/checkpoints"
  fi
  CHECKPOINT_ROOT="$("$PY" - <<PY
import sys
from pathlib import Path
sys.path.insert(0, "$REPO_ROOT")
from scripts.inspect_drive_gate import resolve_checkpoint_dir
print(resolve_checkpoint_dir(Path("$GATE_ROOT")))
PY
)"

  SCIENTIFIC_MANIFEST_BEFORE="$PREFLIGHT_OUTPUT/scientific_manifest.before"
  {
    find "$ORIGINAL_110_ROOT" -type f 2>/dev/null | sort | shasum -a 256
    find "$CHECKPOINT_ROOT" -type f 2>/dev/null | sort | shasum -a 256
  } > "$SCIENTIFIC_MANIFEST_BEFORE"
  echo "scientific_manifest_before=$SCIENTIFIC_MANIFEST_BEFORE"

  if [[ "${PREFLIGHT_SKIP_DRIVE_DISCOVERY:-}" == "1" ]]; then
    if [[ ! -f "$DISCOVERY_JSON" ]]; then
      echo "FATAL: PREFLIGHT_SKIP_DRIVE_DISCOVERY=1 but missing $DISCOVERY_JSON" >&2
      exit 1
    fi
    echo "--- drive gate discovery skipped (using existing report) ---"
    echo "drive_discovery_json=$DISCOVERY_JSON"
    echo "drive_discovery_md=$DISCOVERY_MD"
    "$PY" - <<PY
import json
from pathlib import Path
report = json.loads(Path("$DISCOVERY_JSON").read_text(encoding="utf-8"))
sci = report["scientific_results"]
ckpt = report["scientific_checkpoints"]
if sci.get("found_count") != 110 or not sci.get("complete"):
    raise SystemExit("Existing discovery report is not complete for 110 results")
if ckpt.get("found_count") != 5 or not ckpt.get("complete"):
    raise SystemExit("Existing discovery report is not complete for 5 checkpoints")
print("existing_discovery_report_verified=OK")
PY
  else
    echo "--- drive gate discovery (read-only) ---"
    PYTHONPATH="$REPO_ROOT" "$PY" scripts/inspect_drive_gate.py \
      --gate-root "$GATE_ROOT" \
      --config "$GATE_CONFIG" \
      --report-json "$DISCOVERY_JSON" \
      --report-md "$DISCOVERY_MD"
    echo "drive_discovery_json=$DISCOVERY_JSON"
    echo "drive_discovery_md=$DISCOVERY_MD"
  fi

  echo "--- original 110-run scientific validation ---"
  echo "original_results=$ORIGINAL_110_ROOT"
  echo "checkpoint_root=$CHECKPOINT_ROOT"
  PYTHONPATH="$REPO_ROOT/publication_experiments/scripts" "$PY" - <<PY
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path("publication_experiments/scripts")))
from common import build_grid, load_config, sha256_file, validate_result_completion_marker, validate_result_document
config = load_config(Path("$GATE_CONFIG"))
grid = build_grid(config)
root = Path("$ORIGINAL_110_ROOT")
checkpoint_root = Path("$CHECKPOINT_ROOT")
recal = [s for s in grid if s.recalibration_mode != "none"]
missing = []
for spec in grid:
    path = root / f"{spec.run_id}.json"
    if not path.is_file():
        missing.append(spec.run_id)
        continue
    payload = json.loads(path.read_text(encoding="utf-8"))
    validate_result_document(payload, spec.run_id, require_recalibration_evidence=False)
    marker = path.with_suffix(path.suffix + ".complete")
    if marker.is_file():
        validate_result_completion_marker(path, payload)
if missing:
    raise SystemExit(f"Missing {len(missing)} scientific results (first: {missing[0]})")
seeds = sorted({int(s.seed) for s in grid})
taus = sorted({float(s.tau_cov) for s in grid if s.tau_cov is not None})
for seed in seeds:
    ckpt = checkpoint_root / f"resnet18__airplane__s{seed}.pt"
    if not ckpt.is_file():
        raise SystemExit(f"Missing checkpoint: {ckpt}")
    disk_hash = sha256_file(ckpt)
    print(f"checkpoint_sha256_seed_{seed}={disk_hash}")
    seed_checkpoint_hashes = set()
    seed_split_hashes = set()
    for spec in grid:
        if int(spec.seed) != seed:
            continue
        path = root / f"{spec.run_id}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        seed_checkpoint_hashes.add(payload["baseline"]["checkpoint_file_sha256"])
        seed_split_hashes.add(json.dumps(payload["data_integrity"]["split_hashes"], sort_keys=True))
    if len(seed_checkpoint_hashes) != 1:
        raise SystemExit(f"Checkpoint hashes differ within seed {seed}")
    if len(seed_split_hashes) != 1:
        raise SystemExit(f"Split hashes differ within seed {seed}")
    if next(iter(seed_checkpoint_hashes)) != disk_hash:
        raise SystemExit(f"Checkpoint hash mismatch for seed {seed}")
for spec in recal:
    payload = json.loads((root / f"{spec.run_id}.json").read_text(encoding="utf-8"))
    edit = payload.get("edit") or {}
    metrics = payload.get("metrics") or {}
    if spec.edit_kind == "cse":
        if float(edit.get("tau_cov")) != float(spec.tau_cov):
            raise SystemExit(f"CSE tau mismatch for {spec.run_id}")
        if edit.get("selected_channels") is None:
            raise SystemExit(f"CSE subnet missing for {spec.run_id}")
    if spec.edit_kind == "random":
        if edit.get("random_subnet_seed") is None:
            raise SystemExit(f"Random subnet seed missing for {spec.run_id}")
        if not edit.get("selected_channel_indices"):
            raise SystemExit(f"Random mask missing for {spec.run_id}")
    if config["evaluation"]["feature_probe"] and payload.get("feature_probe") is None:
        raise SystemExit(f"Feature probe missing for {spec.run_id}")
    if "forget_logit_distribution" not in metrics:
        raise SystemExit(f"Forget logits missing for {spec.run_id}")
print(f"original_results_discovered={len(grid)}")
print(f"recalibration_proof_conditions={len(recal)}")
print(f"seeds={seeds}")
print(f"tau_cov={taus}")
print("random_mask_identities_resolved=OK")
print("feature_probe_and_logit_artifacts_present=OK")
print("checkpoint_split_seed_tau_resolution=OK")
PY

  echo "--- corrective dry run (write-grid-only; reference source only) ---"
  mkdir -p "$CORRECTIVE_DRY_OUTPUT"
  PYTHONPATH="$REPO_ROOT" "$PY" publication_experiments/scripts/run_publication_suite.py \
    --config "$GATE_CONFIG" \
    --condition-set recalibration-proof \
    --write-grid-only \
    --reference-results "$ORIGINAL_110_ROOT" \
    --output "$CORRECTIVE_DRY_OUTPUT"
  echo "corrective_conditions_generated=55"

  SCIENTIFIC_MANIFEST_AFTER="$PREFLIGHT_OUTPUT/scientific_manifest.after"
  {
    find "$ORIGINAL_110_ROOT" -type f 2>/dev/null | sort | shasum -a 256
    find "$CHECKPOINT_ROOT" -type f 2>/dev/null | sort | shasum -a 256
  } > "$SCIENTIFIC_MANIFEST_AFTER"
  if ! diff -q "$SCIENTIFIC_MANIFEST_BEFORE" "$SCIENTIFIC_MANIFEST_AFTER" >/dev/null; then
    echo "FATAL: scientific results/ or checkpoints/ changed during preflight" >&2
    diff "$SCIENTIFIC_MANIFEST_BEFORE" "$SCIENTIFIC_MANIFEST_AFTER" || true
    exit 1
  fi
  echo "scientific_dirs_unmodified_during_preflight=OK"
  echo "note=gate_root_may_contain_admin_files_outside_results_and_checkpoints"
else
  echo "SKIP: gate discovery and reference-backed dry run (set PREFLIGHT_GATE_ROOT)"
fi

echo "--- real tiny recalibrated bundle ---"
rm -rf "$TINY_OUTPUT" "$CHECKPOINT_OUTPUT"
mkdir -p "$TINY_OUTPUT" "$CHECKPOINT_OUTPUT"
PYTHONPATH="$REPO_ROOT" "$PY" - <<PY
import os
import sys
from pathlib import Path
REPO = Path(".").resolve()
sys.path.insert(0, str(REPO / "publication_experiments" / "scripts"))
from common import build_grid, collect_provenance, load_config, pipeline_sha256
from run_publication_suite import run_one
from runtime import pick_device
config = load_config(REPO / "publication_experiments/configs/resnet18_smoke.yaml")
config["_pipeline_sha256"] = pipeline_sha256(REPO)
grid = build_grid(config)
spec = next(s for s in grid if s.condition == "recalibration_only")
output = Path(os.environ.get("PREFLIGHT_TINY_OUTPUT", "$TINY_OUTPUT"))
checkpoint_output = Path(os.environ.get("PREFLIGHT_CHECKPOINT_OUTPUT", "$CHECKPOINT_OUTPUT"))
provenance = collect_provenance(REPO, config, sys.argv)
device = pick_device()
print(f"Running recalibration-only smoke cell: {spec.run_id} on {device}")
path = run_one(spec, config, output, provenance, device, checkpoint_output, None)
print(f"Wrote {path}")
PY

TINY_JSON="$(find "$TINY_OUTPUT" -maxdepth 1 -name '*.json' ! -name '*.complete' | head -1)"
if [[ -z "$TINY_JSON" ]]; then
  echo "FATAL: no tiny recalibrated JSON produced" >&2
  exit 1
fi
TINY_RUN_ID="$(basename "$TINY_JSON" .json)"
echo "Tiny bundle: $TINY_JSON (run_id=$TINY_RUN_ID)"
case "$TINY_JSON" in
  "$ORIGINAL_110_ROOT"/*) echo "FATAL: tiny bundle inside original results" >&2; exit 1 ;;
esac
echo "tiny_bundle_outside_original_results=OK"

echo "--- production artifact validator ---"
PYTHONPATH="$REPO_ROOT/publication_experiments/scripts" "$PY" - <<PY
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path("publication_experiments/scripts")))
from validate_results import validate_recalibration_bundle
report = validate_recalibration_bundle(Path("$TINY_JSON"), "$TINY_RUN_ID")
print(json.dumps(report, indent=2))
Path("$VALIDATION_STDOUT").write_text(json.dumps(report, indent=2), encoding="utf-8")
if not report.get("complete"):
    raise SystemExit("validate_recalibration_bundle complete=false")
PY

echo "Validator report: $VALIDATION_STDOUT"
echo "CPU_PREFLIGHT_COMPLETE"
