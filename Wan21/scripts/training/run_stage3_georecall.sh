#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.."; pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/Wan21:$ROOT/shared${PYTHONPATH:+:$PYTHONPATH}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
export NCCL_DEBUG=WARN
export NCCL_CROSS_NIC=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
: "${ALLOW_TRAINING:?Set ALLOW_TRAINING=1 only on explicitly allocated GPUs}"
if [[ "$ALLOW_TRAINING" != 1 ]]; then
  echo "Refusing training without ALLOW_TRAINING=1" >&2
  exit 1
fi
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
if count < 1 or len(selected) != count:
    raise SystemExit(f"Selected {len(selected)} GPUs but requested {count} local ranks")
uuids = {row[1].strip() for row in selected}
apps = csv.reader(io.StringIO(subprocess.check_output(
    ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
    text=True, timeout=20)))
if any(row and row[0].strip() in uuids for row in apps):
    raise SystemExit("Refusing to start Stage3 on a GPU occupied by another process")
if any(int(row[2]) >= 1024 or int(row[3]) > 5 for row in selected):
    raise SystemExit("Selected GPUs have not reached the idle memory/utilization thresholds")
print(f"[stage3 readiness] {count} idle GPUs; no existing process was stopped", flush=True)
PY
CONFIG_PATH="${CONFIG_PATH:-Wan21/configs/stage3_georecall.yaml}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-checkpoints/stage3/georecall_$(date -u +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-logs/stage3/$(basename "$CHECKPOINT_DIR")}"
RESUME_FROM="${RESUME_FROM:-none}"
extra=()
[[ -z "${STAGE2_CKPT:-}" ]] || extra=(--generator_ckpt "$STAGE2_CKPT")
mkdir -p "$LOG_DIR"
CACHE_ROOT="$(cd "$LOG_DIR"; pwd)/compile_cache"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$CACHE_ROOT/inductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$CACHE_ROOT/triton}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-2}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
exec torchrun --nproc_per_node="${NUM_GPUS_PER_NODE:-8}" \
  --master_addr="${MASTER_ADDR:-127.0.0.1}" --master_port="${MASTER_PORT:-29751}" \
  Wan21/stage3_train.py --config_path "$CONFIG_PATH" --logdir "$CHECKPOINT_DIR" \
  --log_dir "$LOG_DIR" --resume_from "$RESUME_FROM" "${extra[@]}" "$@"
