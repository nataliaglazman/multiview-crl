#!/bin/bash
# Stage 265: one run's finals lines ("RUN: line", aggregates of its logs) for score265.finals_of. Used by
# job_s265_score.sh and check_export265.sh, so both build them the same way.
#   bash finals265.sh RUN RUN_LOG JOB_LOG STEPS        (STEPS: the steps kept, as an ERE, e.g. "0|50|10000|20000")
# Prints: the job's GPU line; the run's step lines at STEPS (top-1 and training terms); the lines that state its change
# (gate K); for a run with the prediction term, how many 50-step lines carry it and how many of those are finite (gate
# K). NUL bytes are dropped first: Run:ai logs can hold them, and grep would then treat a log as binary.
set -euo pipefail
run=$1 log=$2 joblog=$3 steps=$4
if [ -f "$joblog" ]; then { tr -d '\000' < "$joblog" | grep -aE '^gpu ' | tail -n 1 || true; } | cut -c1-120 | sed "s/^/$run: /"; fi
[ -f "$log" ] || exit 0
{ tr -d '\000' < "$log" | grep -aE "^step +($steps) " | grep -av rebuilt || true; } | cut -c1-200 | sed "s/^/$run: /"
{ tr -d '\000' < "$log" | grep -aE '^(stage 265: |cross-view prediction weight )' || true; } | cut -c1-200 \
    | sed "s/^/$run: /"
tr -d '\000' < "$log" | awk -v run="$run" '
    /^step +[0-9]+ .*s\/step$/ {
        for (i = 3; i < NF; i++) if ($i == "predict") { n++; if ($(i + 1) ~ /^-?[0-9]+\.[0-9]+$/) f++ }
    }
    END { if (n) print run ": predict lines " n " finite " f + 0 }'
