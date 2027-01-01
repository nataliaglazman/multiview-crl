#!/bin/bash
# Stage 361: job_groups.sh and wait361.sh themselves, on made-up people in a mock checkout (10 subsets in place of 100, fewer shuffles and
# noise draws). The job is killed
# once while it works and started again, as Run:ai does; its report must equal the in-process one. ssh and scp are local here.
#   bash mock361.sh WORK_FOLDER WORLD_FOLDER IN_PROCESS.json      (WORLD_FOLDER from test_graph322.py world, IN_PROCESS.json from test_groups361.py run with 10 subsets)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd) W=$1 PLAIN=$3 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
CAUSAL=$(dirname "$HERE") ROOT=$(cd "$HERE/../../../.." && pwd) D=out/burden_feasibility_20261102
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
C=$W/checkout; mkdir -p "$W/bin" "$W/ssh" "$C/$D"/stage{156,320,322,361} "$W/pc"
for x in training models data eval utils; do ln -s "$ROOT/$x" "$C/$x"; done
ln -s "$ROOT/out/regional_pilot_20261028" "$C/out/"
for f in "$ROOT/$D"/*.py; do ln -s "$f" "$C/$D/"; done
for f in "$CAUSAL"/stage156/*.py "$CAUSAL/stage138/measure_names.json"; do ln -s "$f" "$C/$D/stage156/"; done
for s in 90 145 179 225 226 232 263; do ln -s "$CAUSAL/stage$s" "$C/$D/stage$s"; done
cp -r "$2/adni" "$C/$D/adni"; mkdir -p "$C/$D/adni/logs"
S=$C/$D/stage361 B=$C/$D/stage320 A=$C/$D/adni; O=$A/stage361 LOG=$A/logs/stage361.log
sed 's/^DRAWS, PART, BAR = 100/DRAWS, PART, BAR = 10/' "$CAUSAL/stage320/graph320.py" > "$B/graph320.py"; cp "$CAUSAL/stage320/homes.json" "$B/"; cp "$CAUSAL/stage322/graph322.py" "$C/$D/stage322/"; cp "$HERE/group_regions.py" "$S/"
sed -e 's/^COPIES = .*/COPIES = {"measures": 1, "lobes": 4}/' -e 's/^SHUFFLES, ALARMS = 1000/SHUFFLES, ALARMS = 200/' "$HERE/groups361.py" > "$S/groups361.py"
of() { sha256sum "$1" | cut -c1-12; }
sed -e "s/graph320.py:[0-9a-f]*/graph320.py:$(of "$B/graph320.py")/" -e "s/groups361.py:[0-9a-f]*/groups361.py:$(of "$S/groups361.py")/" -e "s/region_adni.py:[0-9a-f]*/region_adni.py:$(of "$CAUSAL/stage156/region_adni.py")/" \
    -e 's/--jobs 16/--jobs 6/' "$HERE/job_groups.sh" > "$S/job_groups.sh"
printf '#!/bin/bash\nexec %s "$@"\n' "$PY" > "$W/bin/python"
printf '#!/bin/bash\nexec bash -c "${!#}"\n' > "$W/ssh/ssh"
printf '#!/bin/bash\nfrom=${@: -2:1}; exec cp "${from#*:}" "${@: -1}"\n' > "$W/ssh/scp"
chmod +x "$W"/bin/* "$W"/ssh/*; export PATH=$W/bin:$PATH
setsid bash "$S/job_groups.sh" >> "$LOG" 2>&1 & pid=$!
until grep -qs '^PEOPLE' "$O"/logs/*.log; do sleep 0.2; kill -0 $pid 2> /dev/null || { echo "ended early"; tail -n 3 "$LOG" "$O"/logs/*.log; exit 1; }; done
sleep 3; kill -9 -- "-$pid"; wait $pid 2> /dev/null; echo "killed while it worked; a report left: $([ -e "$O/score.json" ] && echo yes || echo no)"
bash "$S/job_groups.sh" >> "$LOG" 2>&1; tail -n 1 "$LOG"; tail -n 1 "$LOG" | grep -q 'JOB DONE' || exit 1
"$PY" - "$PLAIN" "$O/score.json" <<'PY' || exit 1
import json, sys
import numpy as np
a, b = (json.load(open(p)) for p in sys.argv[1:])
def far(x, y, at=""):
    assert type(x) is type(y), at
    if isinstance(x, dict):
        assert x.keys() == y.keys(), at
        return max((far(x[k], y[k], f"{at}/{k}") for k in x), default=0)
    if isinstance(x, list):
        try:
            u, v = np.array(x, float), np.array(y, float)
        except (ValueError, TypeError):
            assert x == y, at
            return 0
        assert u.shape == v.shape, at
        return float(np.abs(u - v).max()) if u.size else 0
    return abs(x - y) if isinstance(x, float) else (0 if x == y else 1e9)
print(f"the job's report equals the in-process one (largest difference {far(a, b):.1e})"); assert far(a, b) < 1e-9
PY
before=$(stat -c %Y "$O/score.json"); bash "$S/job_groups.sh" >> "$LOG" 2>&1; tail -n 1 "$LOG" | grep -q 'JOB DONE' && [ "$(stat -c %Y "$O/score.json")" = "$before" ] || exit 1
echo "a start after the end changes nothing"
watch() { rm -rf "$W/pc/home"; mkdir -p "$W/pc/home"; cp "$S/groups361.py" "$S/group_regions.py" "$W/pc/home/"; PATH=$W/ssh:$PATH S361_HOME=$W/pc/home S361_CODE=$B:$C/$D/stage322 S361_KEY=$B/homes.json S361_REMOTE=$A S361_POLL=1 bash -c "$(cat "$HERE/wait361.sh")" > "$W/wait.log" 2>&1; }
watch; cmp -s "$W/pc/home/rules.txt" "$O/rules.txt" && [ -s "$W/pc/home/logs/stage361.log" ] || { echo "the watcher did not bring the report back"; tail -n 5 "$W/wait.log"; exit 1; }
echo "the watcher brings the report back: $(grep '^B. ' "$W/pc/home/rules.txt")"
echo "a note on 012_S_3456" > "$O/logs/extra.log"; bash "$S/job_groups.sh" >> "$LOG" 2>&1; tail -n 1 "$LOG" | cut -c21-
tail -n 1 "$LOG" | grep -q 'holds a subject ID' || exit 1
echo "2026-01-01 00:00:00 JOB DONE" >> "$LOG"; watch; grep 'not copied' "$W/wait.log" || exit 1; [ ! -e "$W/pc/home/logs/extra.log" ] || exit 1
sed -i 's/^FEW/ FEW/' "$S/groups361.py"; bash "$S/job_groups.sh" >> "$LOG" 2>&1; tail -n 1 "$LOG" | cut -c21-
tail -n 1 "$LOG" | grep -q 'groups361.py is not' && echo "MOCK 361 PASSES"
