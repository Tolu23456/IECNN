#!/bin/bash
# Watch one Kaggle kernel to completion, then fetch its outputs.
#
#   scripts/watch_kernel.sh <tag> [out_dir] [interval_s] [max_polls]
#
#   <tag>          kernel name suffix, i.e. the kernel is
#                  voidmaster000/iecnn-<tag>-gpu
#   out_dir        where to fetch outputs (default /tmp/<tag>_out)
#   interval_s     status poll interval (default 60)
#   max_polls      give up after this many polls (default 300 => 5 h)
#
# Log: /tmp/<tag>_watch.log, ending in WATCH_DONE. The Kaggle CLI's status
# strings are checked with a substring match so both the plain and enum forms
# ("COMPLETE" / "KernelWorkerStatus.COMPLETE") terminate the loop.
#
# Notes
#  * One kernel at a time (see docs/protocol.md). This script never pushes.
#  * A kernel can finish with status COMPLETE yet contain no timed results:
#    ARM_SLOW_GATE raises SystemExit(0), and a failed DRY pass writes
#    "exit": "preflight". Always verify RESULT rows in results_<tag>.jsonl.
set -uo pipefail

TAG="${1:?usage: watch_kernel.sh <tag> [out_dir] [interval_s] [max_polls]}"
OUT="${2:-/tmp/${TAG}_out}"
INTERVAL="${3:-60}"
MAX_POLLS="${4:-300}"
KERNEL="voidmaster000/iecnn-${TAG}-gpu"
LOG="/tmp/${TAG}_watch.log"

: > "$LOG"
echo "watching $KERNEL -> $OUT (log $LOG)" | tee -a "$LOG"

for i in $(seq 1 "$MAX_POLLS"); do
  s=$(kaggle kernels status "$KERNEL" 2>&1 | tail -1)
  echo "$(date -u +%H:%M:%S) $s" >> "$LOG"
  case "$s" in
    *COMPLETE*|*ERROR*|*CANCEL*|*FAILED*) break ;;
  esac
  sleep "$INTERVAL"
done

kaggle kernels output "$KERNEL" -p "$OUT" >> "$LOG" 2>&1
ls -la "$OUT" >> "$LOG" 2>&1
echo WATCH_DONE >> "$LOG"
tail -5 "$LOG"
