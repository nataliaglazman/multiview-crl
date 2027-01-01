"""Writes stage 416's two job scripts from the files as they are now: job_train416.sh (stage 330's job_train.sh) and job_read416.sh (the head of stage 384's reading job). Every change is an exact
replacement that must be found the stated number of times.   python make_jobs416.py   (in causal/stage416)"""
import hashlib
import re
from pathlib import Path

sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
R = sha("RULES.md")
assert (sha("../stage330/job_train.sh"), sha("../stage384/job_read384.sh")) == ("22642ca4c9e8", "14fa2a263e01")
STARTS = {"g03": "f349b33028e6", "g05": "4d137bb1c679", "g09": "0cf4d26a0457", "g10": "e4dee3c6548d"}  # F16, seed 42, model_20000.pt


def changed(t, pairs):
    for old, new, *times in pairs:
        assert t.count(old) == (times[0] if times else 1), (old, t.count(old))
        t = t.replace(old, new)
    return t


t = Path("../stage330/job_train.sh").read_text()
t = changed(t, [(t[: t.index("set -uo pipefail")], """#!/bin/bash
# Stage 416 inside one Run:ai V100 (rules: causal/stage416/RULES.md): stage 330's network and training (arm F16, seed 42) on some regions of the 1 mm ADNI scans, side by side, two CPU threads each.
#   bash out/burden_feasibility_20261102/stage416/job_train416.sh ARM gPP...
#   ARM L: goes on from F16's saved network at step 20,000 for 30,000 more steps.   ARM X: from step 0 with --imix, 50,000 steps.
# Stage 330's job_train.sh, written by make_jobs416.py; changed: the two arms, region416.py (window330.py around this stage's trainer copy), the runs' names and folder (adni/stage416), curve416.py (gate G2)
# and the steps that are exported. A run that Run:ai stops goes on from its last save. Always exits 0; the last line says how it ended. S416_* shorten a rehearsal; no job sets them.
"""),
    ("""STEPS=${S330_STEPS:-20000} EVERY=${S330_EVERY:-2000} SAVE=${S330_SAVE:-1000} REBUILD=${S330_REBUILD:-500}
PAUSE=${S330_PAUSE:-30}
""", """EVERY=${S416_EVERY:-2000} SAVE=${S416_SAVE:-1000} REBUILD=${S416_REBUILD:-500} START=${S416_START:-20000} PAUSE=${S416_PAUSE:-30}
"""),
    ("A=${S330_ADNI:-$D/adni} BANK=${S330_BANK:-$D/adni/bank_n4_192} COARSE=${S330_COARSE:-$D/adni/bank_n4_96}", "A=$D/adni BANK=$D/adni/bank_n4_192 COARSE=$D/adni/bank_n4_96"),
    ("H=$D/stage330 O=$A/stage330 CUTS=$A/stage330/boxes", "H=$D/stage416 O=$A/stage416 CUTS=$A/stage330/boxes W=$D/stage330"),
    ("ARM=${1:?usage: job_train.sh ARM SEED gPP...} SEED=${2:?usage: job_train.sh ARM SEED gPP...}\nshift 2\n", "ARM=${1:?usage: job_train416.sh ARM gPP...} SEED=42\nshift\n"),
    ("""case " F16 F64 B16 B64 " in *" $ARM "*) ;; *) stop "unsupported arm $ARM" ;; esac
case " 42 1 2 " in *" $SEED "*) ;; *) stop "unsupported seed $SEED" ;; esac
""", """case "$ARM" in
    L) STEPS=${S416_STEPS:-30000} EXPORTS=${S416_EXPORTS:-10000 20000 30000} NAME=from20k_codebatch_predict0_c32_30k OWN=() ;;
    X) STEPS=${S416_STEPS:-50000} EXPORTS=${S416_EXPORTS:-20000 30000 40000 50000} NAME=imix_codebatch_predict0_c32_50k OWN=(--imix) ;;
    *) stop "unsupported arm $ARM" ;;
esac
[ $# -gt 0 ] || stop "no region"
declare -A SAVED=(""" + " ".join(f"[{g}]={h}" for g, h in STARTS.items()) + """)  # F16's networks at step 20,000
for p in "$@"; do [ -n "${SAVED[$p]:-}" ] || stop "unsupported region $p"; done
f16() { echo "$A/runs/adni_n4_192_F16_$1_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s42"; }  # REGION
"""),
    ("for pair in stage330/window330.py:4ae52d88c660 stage301/warm.py:74919e5963e4", f"for pair in stage416/RULES.md:{R} stage416/region416.py:{sha('region416.py')} stage416/curve416.py:{sha('curve416.py')} stage416/trainer/warm.py:{sha('trainer/warm.py')} stage330/maps330.npz:2b634e72aabc stage330/window330.py:4ae52d88c660"),
    ('[ -e "$O/DONE_cut" ] || stop "the regions are not cut"', """[ -e "$A/stage330/DONE_cut" ] || stop "the regions are not cut"
for p in "$@"; do
    [ -s "$(f16 "$p")/report.json" ] || stop "F16's report of $p is not there"
    [ "$ARM" = X ] || [ "$(sha256sum "$(f16 "$p")/model_$(printf %05d "$START").pt" 2> /dev/null | cut -c1-12)" = "${SAVED[$p]}" ] || stop "F16's saved network of $p is not ${SAVED[$p]}"
done"""),
    ('mkdir -p "$O"/{logs,ckpt,exports,curves} "$A"/{runs,logs,preempted}', 'mkdir -p "$O"/{logs,ckpt,exports,curves,runs,preempted}'),
    ("    --cut-residual)", '    --cut-residual "${OWN[@]}")'),
    ('START stage 330, arm $ARM, seed $SEED, regions $*', 'START stage 416, arm $ARM ($STEPS steps), regions $*'),
    ('python "$H/window330.py" export "$ARM" "$p" "$CUTS"', 'python "$W/window330.py" export F16 "$p" "$CUTS"'),
    ("    local p=$1 run mark tries=0 status stop_at\n", '    local p=$1 run mark tries=0 status said start=()\n    [ "$ARM" = L ] && start=(--init-run "$(f16 "$p")/model_$(printf %05d "$START").pt")\n'),
    ("run=adni_n4_192_${ARM}_${p}_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s$SEED", "run=adni_n4_192_F16_${p}_${NAME}_j3_aeenc_scanonly_s$SEED"),
    ("window330.py train $ARM $p, stage301/warm.py $BANK cold $STEPS $EVERY ${COMMON[*]} --seed", "region416.py train F16 $p, stage416/trainer/warm.py $BANK cold $STEPS $EVERY ${COMMON[*]} ${start[*]} --seed"),
    ("PYTHONPATH=$D/stage301:$D/stage90:$D:$SHIM PY=python", "PYTHONPATH=$H/trainer:$D/stage301:$D/stage90:$D:$SHIM PY=python"),
    ('python "$H/window330.py" train "$ARM" "$p"', 'python "$H/region416.py" train F16 "$p"'),
    ('            "${COMMON[@]}" --seed', '            "${COMMON[@]}" "${start[@]}" --seed'),
    ('grep -qa "^arm $ARM region $p: .* gate M passes"', 'grep -qa "^arm F16 region $p: .* gate M passes"')])
a, b = t.index("    stop_at=$(python"), t.index("declare -A pid")
t = t[:a] + """    said=$(python "$H/curve416.py" "$ARM" "$p" "$O/runs/$run/report.json" "$O/logs/$run.log" "$STEPS" "$EVERY" "$(f16 "$p")/report.json" "$(f16 "$p")/model_$(printf %05d "$START").pt" \\
        "$O/curves/${ARM}_$p.json" "$START" 2>&1) || { echo "$ARM $p: $(tail -n 1 <<< "$said" | cut -c1-400)"; return 1; }
    # shellcheck disable=SC2086
    export_steps "$p" "$run" $EXPORTS || { echo "$ARM $p: an export failed"; return 1; }
    echo done > "$mark"
    echo "$(date '+%F %T') $ARM $p: done; $said"
}

""" + t[b:]
t = t.replace("$A/runs/$run", "$O/runs/$run").replace("$A/runs/$1/report", "$O/runs/$1/report").replace("$A/logs/", "$O/logs/").replace('"$A/preempted"', '"$O/preempted"').replace("$ARM $p s$SEED", "$ARM $p").replace("${ARM}_${p}_s$SEED", "${ARM}_$p").replace("arm $ARM, seed $SEED, regions", "arm $ARM, regions")
assert "$A/logs" not in t and t.count("$A/runs") == 1 and "S330" not in t and "stop_at" not in t
Path("job_train416.sh").write_text(t)

r = Path("../stage384/job_read384.sh").read_text()
head = changed(r[: r.index("FLAGS=")], [
    ("# Stage 384 (rules: causal/stage384/NOTES.md), the first CPU job: readings, gates, recount. Nothing is trained; written by make_jobs384.py.",
     "# Stage 416, last job, one CPU job (rules: causal/stage416/RULES.md): the longer and the i-Mix codes of four regions read with stage 384's reader beside F16's. Nothing is trained; written by make_jobs416.py."),
    ("# Files with one row a person stay in adni/stage384", "# Files with one row a person stay in adni/stage416"), ("O=$D/adni/stage384 H=$D/stage384", "O=$D/adni/stage416 H=$D/stage416"), ("START stage 384 read", "START stage 416 read"),
    ("export PYTHONPATH=$H:", "export PYTHONPATH=$H:$D/stage384:"), ('sha256sum "$H/rules_frozen.md"', 'sha256sum "$H/RULES.md"'), ("for m, d in {'read384': 'stage384',", "for m, d in {'read416': 'stage416', 'curve416': 'stage416', 'read384': 'stage384',")])
head = re.sub(r"^check \$H/(\S+) \w+\n", "", head, flags=re.M)
own = "".join(f"check $H/{f} {sha(f)}\n" for f in ("RULES.md", "read416.py", "curve416.py")) + "".join(f"check $D/{f} {sha('../' + f)}\n" for f in ("stage384/read384.py", "stage222/memorisation.py", "stage222/seed_stability.py"))
assert head.count('mkdir -p "$O/logs"') == 1 and "stage384/joined" not in head
Path("job_read416.sh").write_text(head.replace('mkdir -p "$O/logs"', own + 'mkdir -p "$O/logs"') + r"""step() { # NAME COMMAND ARGS...
    local name=$1; shift
    python "$H/read416.py" "$@" > "$O/logs/$name.log" 2>&1 || stop "$name: $(grep -v '^ARM\|^GRAM' "$O/logs/$name.log" | tail -n 1 | cut -c1-500)"
    echo "$(date '+%F %T') $name: $(tail -n 1 "$O/logs/$name.log" | cut -c1-900)"
}
[ -s "$A/stage384/parts/all_Rc_0_side.npy" ] && [ -s "$A/stage384/local/people.npz" ] || stop "stage 384's readings are not there"
step join join "$O" "$A"
step prepare prepare "$O" "$A"
step arms arms "$O" --jobs 14
step memorise memorise "$O" --jobs 8
step result result "$O" "$A"
step rule rule "$O"
clean "$O"/*.json "$O/rule.txt" "$O"/curves/*.json "$O"/logs/{join,prepare,arms,memorise,result,rule}.log
echo "$(date '+%F %T') JOB DONE reading"
""")
print("written; rules", R, "trainer", sha("trainer/warm.py"))
