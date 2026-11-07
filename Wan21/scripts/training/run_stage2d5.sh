#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
: "${STAGE2_CKPT:?Set STAGE2_CKPT to a complete Stage2 model.pt}"
: "${EVENT_MANIFEST:?Set EVENT_MANIFEST to the encoded stage2d5_manifest.json}"
: "${CHECKPOINT_DIR:?Set a new CHECKPOINT_DIR for Stage2d5}"
: "${LOG_DIR:?Set a new LOG_DIR for Stage2d5}"
: "${ALLOW_TRAINING:?Set ALLOW_TRAINING=1 only on explicitly allocated GPUs}"
if [[ "$ALLOW_TRAINING" != 1 ]]; then
  echo "Refusing training without ALLOW_TRAINING=1" >&2
  exit 1
fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NCCL_CROSS_NIC="${NCCL_CROSS_NIC:-1}"
python - <<'PY'
import csv
import io
import os
import subprocess

cards = list(csv.reader(io.StringIO(subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu",
     "--format=csv,noheader,nounits"], text=True, timeout=20))))
visible = os.environ.get("CUDA_VISIBLE_DEVICES")
if visible is None:
    selected = cards
else:
    names = [name.strip() for name in visible.split(",")]
    selected = [row for row in cards if row[0].strip() in names or row[1].strip() in names]
    if len(selected) != len(names):
        raise SystemExit("CUDA_VISIBLE_DEVICES must identify distinct available GPU indices or UUIDs")
count = int(os.environ.get("NUM_GPUS_PER_NODE", "8"))
if len(selected) != count:
    raise SystemExit(f"Selected {len(selected)} GPUs but requested {count} local ranks")
uuids = {row[1].strip() for row in selected}
apps = csv.reader(io.StringIO(subprocess.check_output(
    ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
    text=True, timeout=20)))
if any(row and row[0].strip() in uuids for row in apps):
    raise SystemExit("Refusing to start Stage2d5 on a GPU occupied by another process")
if any(int(row[2]) >= 1024 or int(row[3]) > 5 for row in selected):
    raise SystemExit("Selected GPUs have not reached the idle memory/utilization thresholds")
print(f"[stage2d5 readiness] {count} idle GPUs; no existing process was stopped", flush=True)
PY
args=(
  --config_path "${CONFIG_PATH:-Wan21/configs/stage2d5.yaml}"
  --generator_ckpt "$STAGE2_CKPT"
  --event_manifest "$EVENT_MANIFEST"
  --logdir "$CHECKPOINT_DIR" --log_dir "$LOG_DIR"
  --resume_from "${RESUME_FROM:-none}" --allow-training
)
if [[ -n "${REPLAY_LMDB:-}" ]]; then args+=(--data_path "$REPLAY_LMDB"); fi
if [[ -n "${MAX_STEPS:-}" ]]; then args+=(--max_steps "$MAX_STEPS"); fi
exec torchrun --nnodes=1 --nproc_per_node="${NUM_GPUS_PER_NODE:-8}" \
  --master_addr=127.0.0.1 --master_port="${MASTER_PORT:-29845}" \
  Wan21/stage2d5_train.py "${args[@]}" "$@"
