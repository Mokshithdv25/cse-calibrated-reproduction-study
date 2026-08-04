# Colab gate preflight (CPU)

Mac-side packaging is done. Colab execution requires a **CPU runtime** with Drive mounted.

## Mac: package (already done)

```bash
/private/tmp/cse-corrective-preflight.tgz   # ~916 KB, includes .git + staged patch
```

Upload that file to Colab as `/content/cse-corrective-preflight.tgz`.

## Colab: extract + mount

```bash
!tar -xzf /content/cse-corrective-preflight.tgz -C /content
%cd /content/cse-calibrated-reproduction-study-corrective-backup
```

```python
from google.colab import drive
drive.mount("/content/drive")
```

## Colab: discovery first (required gate)

```bash
!mkdir -p /content/drive/MyDrive/cse_phase2/preflight_v2
!python3 -m pip install -q pyyaml

!PYTHONPATH=/content/cse-calibrated-reproduction-study-corrective-backup \
python scripts/inspect_drive_gate.py \
  --gate-root /content/drive/MyDrive/cse_phase2/airplane_5seed_random_probe_gate \
  --report-json /content/drive/MyDrive/cse_phase2/preflight_v2/drive_gate_discovery.json \
  --report-md /content/drive/MyDrive/cse_phase2/preflight_v2/drive_gate_discovery.md
```

Review: **110** results, **5** checkpoints (`scientific_results.complete` and
`scientific_checkpoints.complete` both true).

## Colab: preflight (only after discovery passes)

```bash
!PREFLIGHT_GATE_ROOT="/content/drive/MyDrive/cse_phase2/airplane_5seed_random_probe_gate" \
PREFLIGHT_OUTPUT_ROOT="/content/drive/MyDrive/cse_phase2/preflight_v2" \
PREFLIGHT_CIFAR_SOURCE="/content/drive/MyDrive/cse_phase2/data/cifar-10-python.tar.gz" \
PREFLIGHT_SKIP_DRIVE_DISCOVERY=1 \
bash scripts/cpu_preflight.sh
```

All outputs go under `preflight_v2/` including `preflight_reference_run.log`.
Scientific `results/` and `checkpoints/` are session-hashed before/after; preflight
must print `scientific_dirs_unmodified_during_preflight=OK`.

## Pass gate

Log must end with `CPU_PREFLIGHT_COMPLETE`.

Alternative one-shot (same sequence): `bash scripts/colab_gate_preflight_sequence.sh`

Or open `notebooks/Corrective_Gate_Preflight.ipynb` in Colab.

**Do not commit, push, or allocate G4 until preflight passes.**
