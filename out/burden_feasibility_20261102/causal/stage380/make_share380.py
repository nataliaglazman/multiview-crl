"""Writes share380.sh from job380.sh, for the second half of the job (the lists with a code). As help380.sh it has the job's own checks, settings and commands and only adds finished parts. Each part is
claimed first (a folder in claims/), so that no two helpers do the same one. The longest parts go first, then towards the front where the job itself is. The job ignores the claims: a part that a
stopped helper leaves behind is done by the job."""
from pathlib import Path

H = Path(__file__).resolve().parent
src = (H / "job380.sh").read_text()
top, rest = src.split("run() { ", 1)
old = '    [ -s "$O/$to/$f.npz" ] && return 0\n'
assert top.count(old) == 1 and top.count('> "$O/logs/$f.log" 2>&1') == 1 and "JOB FAILED" in top
top = top.replace(old, old + '    mkdir "$O/claims/$f" 2> /dev/null || return 0\n').replace('> "$O/logs/$f.log" 2>&1', '> "$O/logs/share$I/$f.log" 2>&1').replace("JOB FAILED", "HELPER STOPPED")
first, second = top.split("set -uo pipefail\n", 1)
head = "#!/bin/bash\n# Stage 380: helper I for the second half of the job, written by make_share380.py from job380.sh.   bash share380.sh I\nset -uo pipefail\nexport I=$1\n"
tail = r'''main() { grep -a -q "$1" "$A/logs/stage380_score.log" 2> /dev/null; }
mkdir -p "$O/logs/share$I" "$O/claims"
until main 'CHECKS 1 TO 6 PASS'; do main 'JOB FAILED' && stop "the job stopped"; sleep 5; done
echo "$(date '+%F %T') helper $I: the checks passed"
{ python "$H/rest380.py" list rest | grep '^code' | tac; python "$H/rest380.py" list rest | grep -v '^code' | tac; for w in B A; do for i in $(seq 34 -1 0); do echo "fit $w $i"; done; done; } > "$T/order"
[ "$(sort -u "$T/order" | wc -l)" = 385 ] || stop "the list of parts"
xargs -P 14 -L 1 bash -c 'one "$@"' _ < "$T/order" || stop "a part failed"
echo "$(date '+%F %T') HELPER DONE $I"
'''
(H / "share380.sh").write_text(head + second + tail)
print("share380.sh:", len((head + second + tail).splitlines()), "lines")
