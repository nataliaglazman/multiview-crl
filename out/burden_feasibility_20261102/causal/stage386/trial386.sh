#!/bin/bash
# Stage 386: the job script itself, start to end, on made-up people laid out like the cluster's folder.   bash trial386.sh WORK
# Changed for the trial, on copies: 10 subsets of people instead of 100 for stage 320's rule, the made-up people's counts, checksums of made-up files, 4 workers.
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd) W=$1 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
C=$(dirname "$H") ROOT=$(cd "$H/../../../.." && pwd) D=out/burden_feasibility_20261102
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
M=$W/checkout; R=$M/$D; mkdir -p "$R" "$M/out" "$W/bin"
for x in training models data eval utils; do ln -s "$ROOT/$x" "$M/$x"; done
ln -s "$ROOT/out/regional_pilot_20261028" "$M/out/"
cp "$ROOT/$D"/*.py "$R/"
for s in 90 156 179 187 225 226 232 251 260 263 281 320 322 361; do mkdir -p "$R/stage$s"; cp "$C/stage$s"/*.py "$C/stage$s"/*.json "$R/stage$s/" 2> /dev/null; done
rm -f "$R"/stage361/score.json "$R"/stage320/score.json
mkdir -p "$R/stage304/quick" "$R/stage386"; cp "$C"/stage304/quick/*.{py,json} "$R/stage304/quick/"; cp "$C/stage138/measure_names.json" "$R/stage156/"; cp "$C/stage138/measure_names.json" "$R/stage187/"
cp -r "$C"/stage371/cluster_code/. "$R/"
if [ -n "${WORLD:-}" ]; then mv "$WORLD" "$W/world"; else "$PY" "$C/stage322/test_graph322.py" world "$W/world" > "$W/world.log" 2>&1 || { tail -n 5 "$W/world.log"; exit 1; }; fi
echo "$(date '+%T') world made"
"$PY" "$H/small361.py" "$W/world" "$W/score361.json" > "$W/s361.log" 2>&1; [ -s "$W/score361.json" ] || { tail -n 5 "$W/s361.log"; exit 1; }
echo "$(date '+%T') stage 361's report made"
mv "$W/world/adni" "$R/adni"; A=$R/adni; mkdir -p "$A/stage361" "$A/bank_n4_64"; cp "$W/score361.json" "$A/stage361/score.json"; cp "$A/bank_n4_96/manifest.csv" "$A/bank_n4_64/"
sed -i 's/^DRAWS, PART, BAR = 100/DRAWS, PART, BAR = 10/' "$R/stage320/graph320.py"
S=$R/stage386; cp "$H"/{RULES.md,ways386.py,combine386.py,recount386.py,measures371.json,world386.py} "$S/"
"$PY" "$S/world386.py" codes "$A" || exit 1
cd "$M" || exit 1
READ=$S:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
PYTHONPATH=$READ "$PY" "$S/world386.py" saved "$A" "$S/saved386.json" > "$W/saved.log" 2>&1 || { tail -n 5 "$W/saved.log"; exit 1; }
read -r _ old new < <(grep '^PEOPLE' "$W/saved.log"); echo "$(date '+%T') $old trained on, $new new"
sed -i "s/^TRAINED, NEW, UNITS = 710, 272/TRAINED, NEW, UNITS = $old, $new/" "$S/combine386.py"
"$PY" - "$S/combine386.py" "$A" <<'P'
import hashlib, re, sys
t = open(sys.argv[1]).read()
for f, s in re.findall(r'"(stage3\d\d/joined/\S+?\.npz)", "([0-9a-f]{12})"', t):
    t = t.replace(s, hashlib.sha256(open(f"{sys.argv[2]}/{f}", "rb").read()).hexdigest()[:12])
open(sys.argv[1], "w").write(t)
P
"$PY" "$H/make_job386.py" "$S" | head -1
"$PY" - "$S/job386.sh" "$R" <<'P'
import hashlib, re, sys
t, root = open(sys.argv[1]).read(), sys.argv[2]
def new(m):
    f, s = m.groups(); now = hashlib.sha256(open(f"{root}/{f}", "rb").read()).hexdigest()[:12]
    if now != s: print("made-up or changed for the trial:", f)
    return f"{f}:{now}"
t = re.sub(r"(\S+):([0-9a-f]{12})", new, t).replace("JOBS=8", "JOBS=4")
open(sys.argv[1], "w").write(t)
P
printf '#!/bin/bash\nexec %s "$@"\n' "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"; export PATH=$W/bin:$PATH
bash "$S/job386.sh" > "$W/job.log" 2>&1; cat "$W/job.log"; cat "$A/stage386/rule.txt"
tail -n 1 "$W/job.log" | grep -q 'JOB DONE$' && echo "TRIAL PASSES"
