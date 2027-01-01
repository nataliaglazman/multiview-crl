"""Writes help380.sh from job380.sh: the same checks, settings and commands, but it only adds finished parts to the job's folder. It starts at another place in the lists than the job, so that several
machines share the work; whatever is there already is skipped, by the job and by the helpers. It decides nothing: the job alone runs the checks, joins and reads."""
from pathlib import Path

H = Path(__file__).resolve().parent
src = (H / "job380.sh").read_text()
top, rest = src.split("run() { ", 1)
assert '> "$O/logs/$f.log" 2>&1' in top and "JOB FAILED" in top
top = top.replace('> "$O/logs/$f.log" 2>&1', '> "$O/logs/help$I/$f.log" 2>&1').replace("JOB FAILED", "HELPER STOPPED")
first, second = top.split("set -uo pipefail\n", 1)
head = "#!/bin/bash\n# Stage 380: helper I (1, 2 or 3) of the job, written by make_help380.py from job380.sh.   bash help380.sh I\nset -uo pipefail\nexport I=$1\n"
tail = r'''run() { xargs -P 14 -L 1 bash -c 'one "$@"' _ || stop "a part failed"; }
order() { python -c '
import sys
x, i = [y for y in sys.stdin.read().splitlines() if y], int(sys.argv[1])
n = len(x) // 2
print("\n".join({1: x[::-1], 2: x[n:] + x[:n], 3: x[:n][::-1] + x[n:][::-1]}[i]))' "$I"; }
main() { grep -a -q "$1" "$A/logs/stage380_score.log" 2> /dev/null; }
mkdir -p "$O/logs/help$I"
run < <(python "$H/rest380.py" list first | order)
echo "$(date '+%F %T') helper $I: the first parts are done; waits for the checks"
until main 'CHECKS 1 TO 6 PASS'; do main 'JOB FAILED' && stop "the job stopped"; sleep 10; done
run < <({ for w in A B; do for i in $(seq 0 34); do echo "fit $w $i"; done; done; python "$H/rest380.py" list rest; } | order)
echo "$(date '+%F %T') HELPER DONE $I"
'''
(H / "help380.sh").write_text(head + second + tail)
print("help380.sh:", len((head + second + tail).splitlines()), "lines")
