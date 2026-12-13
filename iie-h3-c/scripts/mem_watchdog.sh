#!/usr/bin/env bash
# mem_watchdog.sh — Unified-memory peak tracker & safety cap for Dell GB10 (121 GiB LPDDR5X)
# Usage: mem_watchdog.sh <cap_gib> <cmd...>
set -euo pipefail
CAP_GIB="${1:?Usage: mem_watchdog.sh <cap_gib> <cmd...>}"
shift

"$@" &
CHILD_PID=$!
PEAK_USED_MIB=0
CAP_MIB=$((CAP_GIB * 1024))

cleanup() {
    kill "$CHILD_PID" 2>/dev/null || true
}
trap cleanup INT TERM

while kill -0 "$CHILD_PID" 2>/dev/null; do
    # On GB10 unified memory, MemTotal - MemAvailable reflects real GPU+CPU residency
    USED_MIB=$(awk '/MemTotal:/{t=$2} /MemAvailable:/{a=$2} END{printf "%d", (t-a)/1024}' /proc/meminfo)
    if [ "$USED_MIB" -gt "$PEAK_USED_MIB" ]; then
        PEAK_USED_MIB="$USED_MIB"
    fi
    if [ "$USED_MIB" -gt "$CAP_MIB" ]; then
        echo "[mem_watchdog] ABORT: Unified RAM used ${USED_MIB} MiB > cap ${CAP_MIB} MiB (${CAP_GIB} GiB)!" >&2
        kill -TERM "$CHILD_PID" 2>/dev/null || true
        sleep 2
        kill -KILL "$CHILD_PID" 2>/dev/null || true
        exit 137
    fi
    sleep 1
done

wait "$CHILD_PID"
RC=$?
PEAK_GIB=$(awk -v m="$PEAK_USED_MIB" 'BEGIN{printf "%.2f", m/1024.0}')
echo "[mem_watchdog] Exit=${RC} | Peak host+GPU unified RAM used: ${PEAK_GIB} GiB (cap ${CAP_GIB} GiB)" >&2
exit "$RC"
