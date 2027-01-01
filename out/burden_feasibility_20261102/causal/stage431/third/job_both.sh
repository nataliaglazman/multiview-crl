#!/bin/bash
# One job without a graphics card, three parts that don't need each other: stage 425's codes read by the other three studies; stage 431's third scoring; stage 432's second program and bias.
# One part's failure does not stop the next. Written by third/make_job.py.
cd "$(dirname "$0")" || exit 0
part() { bash "${@:2}" 2>&1 | sed -u "s/JOB DONE/PART $1 DONE/; s/JOB FAILED/PART $1 FAILED/" | tee "$tmp"; ends="$ends; $(tail -n 1 "$tmp" | grep -oE "PART $1 (DONE|FAILED).*" | cut -c1-200 | grep . || echo "PART $1 FAILED: it ended without a last line")"; }
tmp=$(mktemp); ends=""
part 425 job_431c.sh older
part 431 job_431c.sh main
part 432 job_432b.sh
case "$ends" in *FAILED*) echo "$(date '+%F %T') JOB FAILED in a part$ends" ;; *) echo "$(date '+%F %T') JOB DONE$ends" ;; esac
exit 0
