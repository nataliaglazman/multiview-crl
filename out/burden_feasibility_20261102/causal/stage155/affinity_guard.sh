#!/bin/bash
# Stage 155's CPU guard (added 7 Dec about 23:15, after the S16 session's note at 23:02: parallel CPU jobs on this PC
# can have their threads silently pinned to two cores). While run.sh runs, every minute: any of its Python processes
# with a thread allowed fewer than all 16 CPUs is widened with taskset (placement does not change results). Each
# Python process's CPU masks are logged once after its first minute, and every fix, to affinity.log. Exits when
# run.sh exits.
set -uo pipefail
RUN=${1:?usage: affinity_guard.sh RUN_SH_PID}
LOG=${AFFINITY_LOG:-"$(cd "$(dirname "$0")" && pwd)/affinity.log"}
ALL=0-15
declare -A seen
tree() {
    local p
    for p in $(pgrep -P "$1"); do
        echo "$p"
        tree "$p"
    done
}
masks() {
    grep -h Cpus_allowed_list /proc/"$1"/task/*/status 2> /dev/null | awk '{print $2}' | sort | uniq -c |
        awk '{printf "%s%s x%s", (NR > 1 ? ", " : ""), $2, $1}'
}
narrow() {
    grep -h Cpus_allowed_list /proc/"$1"/task/*/status 2> /dev/null | awk -v all="$ALL" '$2 != all' | wc -l
}
args() {
    tr '\0' ' ' < /proc/"$1"/cmdline 2> /dev/null | cut -c1-100
}
echo "$(date '+%F %T') guarding run.sh $RUN" >> "$LOG"
while kill -0 "$RUN" 2> /dev/null; do
    for p in $(tree "$RUN"); do
        case "$(cat /proc/"$p"/comm 2> /dev/null)" in
            python*) ;;
            *) continue ;;
        esac
        if [ "$(narrow "$p")" -gt 0 ]; then
            before=$(masks "$p")
            taskset -a -p -c "$ALL" "$p" > /dev/null 2>&1
            echo "$(date '+%F %T') FIXED $p: $before -> $(masks "$p")  ($(args "$p"))" >> "$LOG"
        fi
        age=$(ps -o etimes= -p "$p" 2> /dev/null | tr -d ' ')
        if [ -z "${seen[$p]:-}" ] && [ -n "$age" ] && [ "$age" -ge 60 ]; then
            seen[$p]=1
            echo "$(date '+%F %T') $p after ${age}s: $(masks "$p")  ($(args "$p"))" >> "$LOG"
        fi
    done
    sleep 60
done
echo "$(date '+%F %T') run.sh $RUN ended" >> "$LOG"
