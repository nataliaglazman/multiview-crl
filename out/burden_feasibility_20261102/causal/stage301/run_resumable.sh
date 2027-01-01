#!/bin/bash
# Stage 301 (rules in causal/stage301/NOTES.md): runs one training command so that a run stopped by Run:ai (or a crash)
# continues from its resume.pt instead of training again from step 0.
#   [HEADER="first log line"] [PY=python] run_resumable.sh LOG RUN ASIDE -- COMMAND...
# COMMAND is stage 301's warm.py writing RUN, with --resume-every N. A run whose log ends in DONE (with its report.json)
# is left alone. A run with a resume.pt and a log has the log cut to the lines up to the saved step and one line added,
# and the same command continues it, appending to the log; the trainer itself refuses a resume.pt from another trainer,
# GPU type or arguments (exit 3, "resume refused"), and the run then goes aside as below. Any other partial run (no
# resume.pt, or an unreadable one) is moved into ASIDE with its log, as the stage job scripts do, and COMMAND trains
# from step 0, its log starting with HEADER when given. Exit status: COMMAND's.
set -uo pipefail
[ $# -ge 5 ] && [ "$4" = -- ] || { echo "usage: run_resumable.sh LOG RUN ASIDE -- COMMAND..."; exit 2; }
LOG=$1 RUN=$2 ASIDE=$3
shift 4
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python}
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2> /dev/null | head -1)

aside() {  # REASON: move the partial run and its log aside
    local q="$ASIDE/$(basename "$RUN")_$(date +%m%d_%H%M%S)"
    mkdir -p "$q" || exit 1
    for f in "$RUN" "$LOG"; do if [ -e "$f" ]; then mv "$f" "$q/" || exit 1; fi; done
    echo "$(date '+%F %T') $(basename "$RUN"): $1; moved to $q, training from step 0"
}

fresh() {  # COMMAND...: train from step 0 into a new log
    { if [ -n "${HEADER:-}" ]; then echo "$HEADER"; fi; "$@"; } > "$LOG" 2>&1
}

if [ -e "$LOG" ] && grep -qx DONE "$LOG" && [ -e "$RUN/report.json" ]; then
    echo "$(date '+%F %T') $(basename "$RUN") is already done"
    exit 0
fi
if [ -e "$RUN/resume.pt" ] && [ -e "$LOG" ] && step=$("$PY" "$HERE/resume301.py" step "$RUN"); then
    "$PY" "$HERE/resume301.py" cut "$LOG" "$step" || exit 1
    echo "$(date '+%F %T') stopped after the save at step $step; continued on $(hostname) ($gpu) by stage 301's run_resumable.sh" >> "$LOG"
    echo "$(date '+%F %T') $(basename "$RUN"): continuing from step $step"
    "$@" >> "$LOG" 2>&1
    status=$?
    if [ $status = 3 ] && grep -q '^resume refused' "$LOG"; then
        aside "$(grep -m1 '^resume refused' "$LOG")"
        fresh "$@"
        status=$?
    fi
    exit $status
fi
if [ -e "$RUN" ] || [ -e "$LOG" ]; then aside "a partial run without a usable resume.pt"; fi
fresh "$@"
exit $?
