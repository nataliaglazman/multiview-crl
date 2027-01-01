"""Writes stage 403's files from the files as they are now: curve403.py (stage 330's curve330.py for 64 code numbers), job_c403.sh (stage 330's job_train.sh), job_a403.sh (stage 352's job_train352.sh),
job_read403.sh (the head of stage 384's reading job). Every change is an exact replacement that must be found the stated number of times.   python make_jobs403.py   (in causal/stage403)"""
import hashlib
import re
from pathlib import Path

sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
R = sha("RULES.md")
assert (sha("../stage330/curve330.py"), sha("../stage330/job_train.sh"), sha("../stage352/job_train352.sh"), sha("../stage352/curve352.py")) == ("4159b12bc8f7", "22642ca4c9e8", "c12a620b45e5", "ee7f90a0f50d")


def changed(t, pairs):
    for old, new, *times in pairs:
        assert t.count(old) == (times[0] if times else 1), (old, t.count(old))
        t = t.replace(old, new)
    return t


Path("curve403.py").write_text(changed(Path("../stage330/curve330.py").read_text(), [
    ('"""Stage 330: one run', '"""Stage 403 (stage 330\'s curve330.py for 64 code numbers; written by make_jobs403.py): one run'), ('"content_units": "32"', '"content_units": "64"')]))
C = sha("curve403.py")
FOLDERS = [("$A/runs/", "$O/runs/", None), ("$A/logs/", "$O/logs/", None), ('"$A/preempted"', '"$O/preempted"'), ('mkdir -p "$O"/{logs,ckpt,exports,curves} "$A"/{runs,logs,preempted}', 'mkdir -p "$O"/{logs,ckpt,exports,curves,runs,preempted}'),
           ("--content-units 32", "--content-units 64"), ("d['code_train'].shape[2] == 32", "d['code_train'].shape[2] == 64"), ("holds 32 units a scan", "holds 64 units a scan")]


def folders(t):
    for old, new, *times in FOLDERS:
        assert t.count(old) >= 1 if times else t.count(old) == 1, (old, t.count(old))
        t = t.replace(old, new)
    assert "$A/runs" not in t and "$A/logs" not in t and "units 32" not in t and "== 32" not in t and "_c32_" not in t
    return t


t = Path("../stage330/job_train.sh").read_text()
t = changed(t, [(t[: t.index("set -uo pipefail")], """#!/bin/bash
# Stage 403 inside one Run:ai V100 (rules: causal/stage403/RULES.md): stage 330's contrastive network (arm F16, seed 42) on some regions of the 1 mm ADNI scans with 64 code numbers in place of 32.
#   bash out/burden_feasibility_20261102/stage403/job_c403.sh F16 42 gPP...
# Stage 330's job_train.sh, written by make_jobs403.py; changed: --content-units 64, the runs' names (c64) and their folder (adni/stage403), curve403.py, arm F16 and seed 42 alone.
# It reads stage 330's cut regions. A run that Run:ai stops goes on from its last save. Always exits 0; the last line says how it ended. S330_* shorten a rehearsal; no job sets them.
"""),
    ("H=$D/stage330 O=$A/stage330 CUTS=$A/stage330/boxes", "H=$D/stage403 O=$A/stage403 CUTS=$A/stage330/boxes W=$D/stage330"),
    ('case " F16 F64 B16 B64 " in', 'case " F16 " in'), ('case " 42 1 2 " in', 'case " 42 " in'),
    ("for pair in stage330/window330.py:4ae52d88c660", f"for pair in stage403/RULES.md:{R} stage403/curve403.py:{C} stage330/maps330.npz:2b634e72aabc stage330/window330.py:4ae52d88c660"),
    ('[ -e "$O/DONE_cut" ] || stop "the regions are not cut"', '[ -e "$A/stage330/DONE_cut" ] || stop "the regions are not cut"'),
    ("_c32_20k_j3_aeenc", "_c64_20k_j3_aeenc"), ("mark=$O/DONE_${ARM}_${p}_s$SEED", "mark=$O/DONE_C64_${p}_s$SEED"), ("export_${ARM}_${p}_s$SEED.log", "export_C64_${p}_s$SEED.log"),
    ("$H/window330.py", "$W/window330.py", 2), ("$H/curve330.py", "$H/curve403.py"), ("START stage 330,", "START stage 403 (contrastive, 64 code numbers),")])
Path("job_c403.sh").write_text(folders(t))

t = Path("../stage352/job_train352.sh").read_text()
t = changed(t, [(t[: t.index("set -uo pipefail")], """#!/bin/bash
# Stage 403 inside one Run:ai V100 (rules: causal/stage403/RULES.md): stage 352's region autoencoder (seed 42) on some regions of the 1 mm ADNI scans with 64 code numbers in place of 32.
#   bash out/burden_feasibility_20261102/stage403/job_a403.sh 42 gPP...
# Stage 352's job_train352.sh, written by make_jobs403.py; changed: --content-units 64, the runs' names (c64) and their folder (adni/stage403), and the codes are exported at every kept step (2,000 to 20,000),
# so that this job needs no contrastive partner: the reading job checks each run against its partner (curve352.py) and takes the partner's stop. Always exits 0; the last line says how it ended.
# S352_* shorten or redirect a rehearsal; no job sets them.
"""),
    ("H=$D/stage352 O=$A/stage352 CUTS=${S352_CUTS:-$A/stage330/boxes} PARTNER=${S352_PARTNER:-$A}", "H=$D/stage352 O=$A/stage403 CUTS=${S352_CUTS:-$A/stage330/boxes}"),
    ("for pair in stage352/regions352.py:eb1bd3d5bdab", f"for pair in stage403/RULES.md:{R} stage352/regions352.py:eb1bd3d5bdab"),
    ("_c32_20k_j3_aerecon", "_c64_20k_j3_aerecon"), ("mark=$O/DONE_${ARM}_${p}_s$SEED", "mark=$O/DONE_A64_${p}_s$SEED"), ("export_${ARM}_${p}_s$SEED.log", "export_A64_${p}_s$SEED.log"),
    ("""    stops=$(python "$H/curve352.py" "$A/runs/$run/report.json" "$A/logs/$run.log" "$PARTNER/runs/${run/aerecon/aeenc}/report.json" "$PARTNER/stage330/curves/F16_${p}_s$SEED.json" \\
        "$p" "$SEED" "$STEPS" "$EVERY" "$O/curves/${p}_s$SEED.json" 2>&1) || { echo "$ARM $p s$SEED: $stops"; return 1; }
""", """    [ "$(ls "$A/runs/$run"/model_*.pt 2> /dev/null | wc -l)" -ge $((STEPS / EVERY)) ] || { echo "$ARM $p s$SEED: kept checkpoints are missing"; return 1; }
    stops=$(seq -s ' ' "$EVERY" "$EVERY" "$STEPS")
"""),
    ("done, own best step and its partner's: $stops", "done, codes exported at steps $stops"), ("START stage 352,", "START stage 403 (autoencoder, 64 code numbers),")])
Path("job_a403.sh").write_text(folders(t))

r = Path("../stage384/job_read384.sh").read_text()
head = changed(r[: r.index("FLAGS=")], [
    ("# Stage 384 (rules: causal/stage384/NOTES.md), the first CPU job: readings, gates, recount. Nothing is trained; written by make_jobs384.py.",
     "# Stage 403, last job, one CPU job (rules: causal/stage403/RULES.md): the 64-number region codes read with stage 384's reader beside the saved 32-number ones. Nothing is trained; written by make_jobs403.py."),
    ("# Files with one row a person stay in adni/stage384", "# Files with one row a person stay in adni/stage403"), ("O=$D/adni/stage384 H=$D/stage384", "O=$D/adni/stage403 H=$D/stage403"), ("START stage 384 read", "START stage 403 read"),
    ("export PYTHONPATH=$H:", "export PYTHONPATH=$H:$D/stage384:"), ('sha256sum "$H/rules_frozen.md"', 'sha256sum "$H/RULES.md"'), ("for m, d in {'read384': 'stage384',", "for m, d in {'read403': 'stage403', 'read384': 'stage384',")])
head = re.sub(r"^check \$H/(\S+) \w+\n", "", head, flags=re.M)
own = f"check $H/RULES.md {R}\ncheck $H/read403.py {sha('read403.py')}\ncheck $D/stage384/read384.py {sha('../stage384/read384.py')}\ncheck $D/stage352/curve352.py ee7f90a0f50d\n"
assert head.count('mkdir -p "$O/logs"') == 1 and "stage384/joined" not in head
Path("job_read403.sh").write_text(head.replace('mkdir -p "$O/logs"', own + 'mkdir -p "$O/logs"') + r"""step() { # NAME COMMAND ARGS...
    local name=$1; shift
    python "$H/read403.py" "$@" > "$O/logs/$name.log" 2>&1 || stop "$name: $(grep -v '^ARM\|^GRAM\|^BIAS' "$O/logs/$name.log" | tail -n 1 | cut -c1-300)"
    echo "$(date '+%F %T') $name: $(tail -n 1 "$O/logs/$name.log" | cut -c1-600)"
}
[ "$(ls "$O"/DONE_C64_g??_s42 2> /dev/null | wc -l)" = 16 ] && [ "$(ls "$O"/DONE_A64_g??_s42 2> /dev/null | wc -l)" = 16 ] || stop "the 32 runs are not all trained"
[ -s "$A/stage384/parts/all_Rc+Rc_0_side.npy" ] && [ -s "$A/stage384/parts/all_Ra_0_side.npy" ] && [ -s "$A/stage384/local/people.npz" ] || stop "stage 384's readings are not there"
step join join "$O" "$A"
step prepare prepare "$O" "$A"
step arms arms "$O" --jobs 15
step bias bias "$O" --jobs 12
step result result "$O" "$A"
step rule rule "$O"
clean "$O"/*.json "$O/rule.txt" "$O"/curves/*.json "$O"/logs/{join,prepare,arms,bias,result,rule}.log
echo "$(date '+%F %T') JOB DONE reading"
""")
print("written; rules", R, "curve403.py", C)
