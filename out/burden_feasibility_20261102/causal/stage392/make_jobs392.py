"""Writes stage 392's three job scripts from the files as they are now: job_check392.sh (CPU), job_train392.sh (stage 330's job_train.sh with named changes), job_read392.sh (CPU, from stage 384's reading job)."""
import hashlib
import re
from pathlib import Path

sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
P, R = sha("peel392.py"), sha("rules_frozen.md") if Path("rules_frozen.md").exists() else "NOT_FROZEN"

Path("job_check392.sh").write_text(rf"""#!/bin/bash
# Stage 392, first job, one CPU job (rules: causal/stage392/NOTES.md): the leftovers of the 16 regions (96 files, about 40 GB, one row a person, they stay in adni/stage392/boxes) and the checks before
# training. Written by make_jobs392.py. Always exits 0; the last line says how it ended, TRAIN or STOP. A pod that is started again keeps the regions that are done.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni O=$D/adni/stage392 H=$D/stage392
stop() {{ echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }}
for pair in $H/peel392.py:{P} $H/rules_frozen.md:{R} $D/stage330/window330.py:4ae52d88c660 $D/stage330/maps330.npz:2b634e72aabc $A/stage330/joined/F16_s42.npz:8e14e1679c13; do
    [ "$(sha256sum "${{pair%:*}}" 2> /dev/null | cut -c1-12)" = "${{pair##*:}}" ] || stop "${{pair%:*}} is not ${{pair##*:}}"
done
[ -e "$A/stage330/DONE_cut" ] || stop "stage 330's regions are not there"
[ -e "$O/DONE_check" ] && {{ echo "$(date '+%F %T') JOB DONE check: $(cat "$O/DONE_check")"; exit 0; }}
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$O/logs" || stop "no folder"
echo "$(date '+%F %T') START stage 392 check on $(hostname)"
python "$H/peel392.py" leftovers "$A" "$O" --jobs 4 >> "$O/logs/leftovers.log" 2>&1 || stop "leftovers: $(tail -n 1 "$O/logs/leftovers.log" | cut -c1-200)"
word=$(sed -n 's/^CHECK 392: //p' "$O/logs/leftovers.log" | tail -n 1 | cut -d, -f1); case "$word" in TRAIN | STOP) ;; *) stop "no word" ;; esac
[ "$word" = STOP ] || [ "$(ls "$O"/boxes/*.npy | wc -l)" = 96 ] || stop "not 96 files"
n=$(cat "$O"/check.json "$O"/regions/*.json "$O/logs/leftovers.log" | grep -a -c -E '[0-9]{{3}}_S_[0-9]{{3,5}}' || true); [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
echo "$word" > "$O/DONE_check"
echo "$(date '+%F %T') JOB DONE check: $word"
""")

t = Path("../stage330/job_train.sh").read_text()


def change(old, new, times=1):
    global t
    assert t.count(old) == times, (old, t.count(old))
    t = t.replace(old, new)


head = t[: t.index("set -uo pipefail")]
change(head, """#!/bin/bash
# Stage 392 inside one Run:ai V100 (rules: causal/stage392/NOTES.md): stage 330's network and training on the leftovers of some regions, side by side, two CPU threads each.
#   bash out/burden_feasibility_20261102/stage392/job_train392.sh F16 1 gPP...
# Stage 330's job_train.sh, written by make_jobs392.py; changed: the folder of the regions, peel392.py around window330.py (gate M against the leftovers), the runs' names and folder, seed 1 alone, --imix (trainer/warm.py) and 18,000 steps,
# and no start without the word TRAIN. A run that Run:ai stops goes on from its last save. Always exits 0; the last line says how it ended. S330_* shorten a rehearsal; no job sets them.
""")
change("H=$D/stage330 O=$A/stage330 CUTS=$A/stage330/boxes", "H=$D/stage392 O=$A/stage392 CUTS=$A/stage392/boxes")
change('case " F16 F64 B16 B64 " in', 'case " F16 " in')
change('case " 42 1 2 " in', 'case " 1 " in')
change("for pair in stage330/window330.py:4ae52d88c660", f"for pair in stage392/peel392.py:{P} stage392/rules_frozen.md:{R} stage330/curve330.py:{sha('../stage330/curve330.py')} stage330/maps330.npz:{sha('../stage330/maps330.npz')} stage330/window330.py:4ae52d88c660")
change("stage301/warm.py:74919e5963e4 stage301/run", f"stage392/trainer/warm.py:{sha('trainer/warm.py')} stage301/run")
change("STEPS=${S330_STEPS:-20000}", "STEPS=${S330_STEPS:-16000}")
change("    --cut-residual)", "    --cut-residual --imix)")
change("stage301/warm.py $BANK cold", "stage392/trainer/warm.py $BANK cold")
change("PYTHONPATH=$D/stage301:$D/stage90:$D:$SHIM PY=python", "PYTHONPATH=$H/trainer:$D/stage301:$D/stage90:$D:$SHIM PY=python")
change('[ -e "$O/DONE_cut" ] || stop "the regions are not cut"', '[ "$(cat "$O/DONE_check" 2> /dev/null)" = TRAIN ] || stop "the check did not say TRAIN"')
change('mkdir -p "$O"/{logs,ckpt,exports,curves} "$A"/{runs,logs,preempted}', 'mkdir -p "$O"/{logs,ckpt,exports,curves,runs,preempted}')
change("run=adni_n4_192_${ARM}_${p}_codebatch", "run=adni_n4_192_${ARM}_${p}_left392_imix_codebatch")
change("_c32_20k_j3_aeenc", "_c32_16k_j3_aeenc")
t = t.replace("$A/runs/", "$O/runs/").replace("$A/logs/", "$O/logs/").replace('"$A/preempted"', '"$O/preempted"').replace("$H/window330.py", "$H/peel392.py").replace("$H/curve330.py", "$D/stage330/curve330.py").replace("): window330.py train", "): peel392.py train")
change("START stage 330,", "START stage 392,")
change("""    grep -qa '^input: the scan alone'""", """    grep -qa "^input of $p: the leftovers of stage 392" "$O/logs/$run.log" || { echo "$ARM $p s$SEED: no line in its log that it read the leftovers"; return 1; }
    grep -qa '^i-Mix: one view mixed each step' "$O/logs/$run.log" || { echo "$ARM $p s$SEED: no i-Mix line in its log"; return 1; }
    grep -qa '^input: the scan alone'""")
assert "$A/runs" not in t and "$A/logs" not in t
Path("job_train392.sh").write_text(t)

r = Path("../stage384/job_read384.sh").read_text()
head = r[: r.index("FLAGS=")]
for old, new in (("# Stage 384 (rules: causal/stage384/NOTES.md), the first CPU job: readings, gates, recount. Nothing is trained; written by make_jobs384.py.", "# Stage 392, last job, one CPU job (rules: causal/stage392/NOTES.md): the second network's code read beside the first, with stage 384's reader. Nothing is trained; written by make_jobs392.py."),
                 ("# Files with one row a person stay in adni/stage384", "# Files with one row a person stay in adni/stage392"), ("O=$D/adni/stage384 H=$D/stage384", "O=$D/adni/stage392 H=$D/stage392"), ("START stage 384 read", "START stage 392 read"),
                 ("export PYTHONPATH=$H:", "export PYTHONPATH=$H:$D/stage384:"), ("for m, d in {'read384': 'stage384',", "for m, d in {'read392': 'stage392', 'recount384': 'stage384', 'read384': 'stage384',")):
    assert head.count(old) == 1, old
    head = head.replace(old, new)
head = re.sub(r"^check \$H/(\S+) \w+\n", "", head, flags=re.M)
own = "".join(f"check $H/{f} {sha(f)}\n" for f in ("rules_frozen.md", "read392.py", "recount392.py")) + "".join(f"check $D/stage384/{f} {sha('../stage384/' + f)}\n" for f in ("read384.py", "recount384.py"))
head = head.replace('mkdir -p "$O/logs"', own + 'mkdir -p "$O/logs"', 1)
Path("job_read392.sh").write_text(head + r"""tables="--anchors $A/stage105/anchors.csv --freesurfer $A/stage138/freesurfer.csv --manifest $A/bank_n4_64/manifest.csv"
step() { # NAME COMMAND ARGS...
    local name=$1; shift
    python "$H/read392.py" "$@" > "$O/logs/$name.log" 2>&1 || stop "$name: $(grep -v '^ARM\|^GRAM\|^BIAS' "$O/logs/$name.log" | tail -n 1 | cut -c1-250)"
    echo "$(date '+%F %T') $name: $(tail -n 1 "$O/logs/$name.log" | cut -c1-600)"
}
[ "$(ls "$O"/DONE_F16_g??_s1 2> /dev/null | wc -l)" = 16 ] || stop "the 16 regions are not all trained"
[ -s "$A/stage384/parts/all_Rc+Rc_1_side.npy" ] || stop "stage 384's readings are not there"
step join join "$O" "$A"
step prepare prepare "$O" "$A"
step arms arms "$O" --jobs 14
for x in AP AC1 AC2; do python "$H/recount392.py" fit "$O" "$A" $x > "$O/logs/fit_$x.log" 2>&1 & done; wait
step bias bias "$O" --jobs 9
python "$H/read392.py" own "$O" "$A" $tables > "$O/logs/own.log" 2>&1 || echo "$(date '+%F %T') the 37 own parts (described) are left out: $(tail -n 1 "$O/logs/own.log" | cut -c1-200)"
step result result "$O" "$A"
python "$H/recount392.py" compare "$O" > "$O/logs/again.log" 2>&1; [ -s "$O/again.json" ] || stop "recount: $(tail -n 1 "$O/logs/again.log" | cut -c1-200)"
step rule rule "$O"
clean "$O"/*.json "$O/rule.txt" "$O"/curves/*.json "$O"/logs/{join,prepare,arms,fit_*,bias,own,result,again,rule}.log
echo "$(date '+%F %T') JOB DONE reading"
""")
print("written; peel392.py", P, "rules", R)
