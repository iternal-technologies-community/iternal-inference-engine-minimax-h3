#!/usr/bin/env bash
# gpu_queue.sh — Serialize GPU jobs on a single GB10 node with flock (no overlapping runs!)
# Adapted from inference-optimisation/scripts/queue.sh
set -euo pipefail
LOCK_FILE="${IIE_GPU_LOCK:-/tmp/iie-h3-c-gpu.lock}"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
    echo "[gpu_queue] Waiting for active GPU job to finish ($LOCK_FILE)..." >&2
    flock 9
fi
echo "[gpu_queue] Acquired GPU lock ($LOCK_FILE) at $(date -Iseconds): $*" >&2
"$@"
