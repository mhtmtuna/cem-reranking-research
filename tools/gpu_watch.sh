#!/usr/bin/env bash
# Pause a running experiment while the GPU is too hot, then continue it.
# Usage: tools/gpu_watch.sh <pid of run_main.sh> <log file>
set -u
MAIN="$1"; LOG="$2"
HOT="${HOT:-80}"; COOL="${COOL:-70}"; INTERVAL="${INTERVAL:-20}"
paused=""; count=0
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
read_temp() {
  if [ -n "${TEMP_FILE:-}" ]; then cat "$TEMP_FILE"; else
    timeout 15 nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -1
  fi
}
resume() { [ -z "$paused" ] || { kill -CONT $paused 2>/dev/null; log "RESUMED ($1)"; paused=""; }; }
# Never leave the experiment paused if this watcher is stopped.
trap 'resume "watcher exit"' EXIT
trap 'exit 0' INT TERM HUP
log "START pid=$MAIN pause>=${HOT}C resume<=${COOL}C"
while kill -0 "$MAIN" 2>/dev/null; do
  temp="$(read_temp)"
  if ! [[ "$temp" =~ ^[0-9]+$ ]]; then
    log "temperature unreadable"; resume "no sensor"
  elif [ -z "$paused" ] && [ "$temp" -ge "$HOT" ]; then
    paused="$(pgrep -P "$MAIN" | tr '\n' ' ')"
    if [ -n "$paused" ]; then kill -STOP $paused 2>/dev/null; log "PAUSED at ${temp}C"; fi
  elif [ -n "$paused" ] && [ "$temp" -le "$COOL" ]; then
    resume "${temp}C"
  fi
  [ $((count % 3)) -ne 0 ] || log "${temp}C${paused:+ (paused)}"
  count=$((count + 1))
  sleep "$INTERVAL"
done
log "END experiment finished"
