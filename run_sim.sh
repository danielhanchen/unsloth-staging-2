#!/usr/bin/env bash
# Usage: run_sim.sh <step>; MNT, BASE_BACKEND, HEAD_BACKEND, SIMHOME set by the workflow.
set -euo pipefail
sim() { python "$SIM" --backend "$1" --home "$SIMHOME/$2" --folder "$MNT/proj" --phase "$3" --label "$2/$4"; }
case "$1" in
  record)
    sim "$BASE_BACKEND" base record before
    sim "$HEAD_BACKEND" head record before
    sim "$BASE_BACKEND" upgrade record before-saved-by-base
    sim "$HEAD_BACKEND" upgrade check before-first-launch-on-head ;;
  check)
    sim "$BASE_BACKEND" base check "$2"
    sim "$HEAD_BACKEND" head check "$2"
    sim "$HEAD_BACKEND" upgrade check "$2" ;;
esac
