"""Writes stage 428's training job from stage 415's: its checks, clock, restarts and export. New: the size of the code and the kind of network are arguments."""
import hashlib

sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:12]
t = open("../stage415/job_train415.sh").read()


def swap(a, b, n=1):
    global t
    assert t.count(a) == n, (t.count(a), a)
    t = t.replace(a, b)


i = t.index("set -uo pipefail")
t = """#!/bin/bash
# Stage 428 (rules: causal/stage428/NOTES.md) inside one Run:ai V100: one network at 2 mm with UNITS numbers a scan. Trained by the unchanged programs of stage 333 (one match) or 415 (with small matches).
#   bash out/burden_feasibility_20261102/stage428/job_train428.sh KIND UNITS SEED      KIND: one or small
# Gate P (once for each kind and seed: the first 500 steps of the saved 512-number run come out again), the run (saved every 1,000 steps: a pod that starts again goes on from there), gate T, its codes
# at step 20,000. At most 75 minutes of a graphics card over all its starts. Written by make_job428.py.
# Always exits 0 (Run:ai would start the pod again); the last line says how it ended. S428_* shorten a test on made-up scans; no job sets them.
""" + t[i:]
j, k = t.index('case "$SEED" in'), t.index("export S415_BOXES")
t = t[:j] + '''case "$SEED" in 42|1|2) ;; *) stop "unsupported seed $SEED" ;; esac
case "$UNITS" in 64|128|256|1024) ;; *) stop "unsupported size $UNITS" ;; esac
case "$KIND" in
    one) MID= WAY=(stage333/whole333.py train) FIRST=stage301 ;;
    small) MID=small256w4_ WAY=(stage415/whole415.py train 4) FIRST=stage415 ;;
    *) stop "unsupported kind $KIND" ;;
esac
me=${KIND}_c${UNITS}_s$SEED
''' + t[k:]
swap("SEED=${1:?usage: job_train415.sh SEED}", "KIND=${1:?KIND} UNITS=${2:?UNITS} SEED=${3:?SEED}")
swap("LIMIT:-4800", "LIMIT:-4500"), swap("H=$D/stage415 O=$A/stage415", "H=$D/stage428 O=$A/stage428")
a, b = t.index("for pair in "), t.index("; do\n    [ \"$(sha256sum")
files = ["stage428/NOTES.md", "stage428/check428.py", *(f"stage415/{x}" for x in ("local415.py", "warm.py", "whole415.py")), "stage333/whole333.py", "stage305/region305.py", *(f"stage301/{x}" for x in ("warm.py", "run_resumable.sh", "resume301.py")),
         "stage228/warm.py", "stage228/export228.py"]
t = t[:a] + "for pair in " + " ".join(f"{f}:{sha('../' + f)}" for f in files) + " stage90/adni_width.py:04369a9e05ec" + t[b:]
swap("TRAIN_PATH=$H:$D/stage333:", "TRAIN_PATH=$D/$FIRST:$D/stage333:")
swap("stage 415, seed $SEED on", "stage 428, $me on")
swap("$O/DONE_s$SEED", "$O/DONE_$me", 2), swap("$O/seconds_s$SEED", "$O/seconds_$me", 4)
a, b = t.index("S=adni_n4_96_"), t.index("trained() {")
t = t[:a] + '''RUN=adni_n4_96_codebatch_predict0_${MID}c${UNITS}_20k_j1p5_aeenc_scanonly_s$SEED
S=${RUN/_c${UNITS}_/_c512_}      # the saved partner with 512 numbers: stage 333's or stage 415's run
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0
    --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed "$SEED" --jitter 1.5)
''' + t[b:]
a, b = t.index("old=$O/repeat"), t.index("tries=0 status=0")
t = t[:a] + '''old=$O/repeat/${S/_c512_20k_/_c512_500_}_for_c$UNITS oldlog=$O/logs/repeat_$me.log gate=$O/repeat_${KIND}_s$SEED.json
if [ ! -e "$gate" ] || ! grep -q '"passes": true' "$gate"; then
    rm -rf "$old"
    PYTHONPATH=$TRAIN_PATH timeout "$(left)" python "$D/${WAY[0]}" "${WAY[@]:1}" "$BANK" "$old" cold 500 500 "${FLAGS[@]}" --content-units 512 > "$oldlog" 2>&1
    trained "$oldlog" "$old" || stop "$me: the repeat did not finish: $(tail -n 1 "$oldlog" | cut -c1-160)"
    said=$(python "$H/check428.py" same "$A/logs/$S.log" "$A/runs/$S/report.json" "$oldlog" "$gate" 2>&1) || stop "$me: $said"
    echo "$(date '+%F %T') $said"; rm -rf "$old"
fi

''' + t[b:]
swap("whole415.py train 4, stage415/warm.py $BANK cold $STEPS $EVERY ${FLAGS[*]} --resume-every $SAVE", "${WAY[*]}, $FIRST/warm.py $BANK cold $STEPS $EVERY ${FLAGS[*]} --content-units $UNITS --resume-every $SAVE")
swap('python "$H/whole415.py" train 4 "$BANK" "$A/runs/$RUN" cold "$STEPS" "$EVERY" "${FLAGS[@]}" --resume-every "$SAVE"', 'python "$D/${WAY[0]}" "${WAY[@]:1}" "$BANK" "$A/runs/$RUN" cold "$STEPS" "$EVERY" "${FLAGS[@]}" --content-units "$UNITS" --resume-every "$SAVE"')
swap(""" '^input: the scan alone' '^small matches: .* weight 4.0'; do
    grep -qa "$line" "$A/logs/$RUN.log" || stop "seed $SEED: its log lacks: $line"
done""", """ '^input: the scan alone' "code units $UNITS\\$"; do
    grep -qa "$line" "$A/logs/$RUN.log" || stop "$me: its log lacks: $line"
done
[ "$(grep -ca '^small matches: .* weight 4.0' "$A/logs/$RUN.log")" -ge 1 ] && has=small || has=one
[ $has = "$KIND" ] || stop "$me: its log is of the other kind\"""")
swap('PYTHONPATH=$TRAIN_PATH python "$H/whole415.py" check "$A/runs/$RUN/report.json" "$A/logs/$RUN.log" "$A/runs/$S/report.json" "$SEED"', 'python "$H/check428.py" check "$A/runs/$RUN/report.json" "$A/logs/$RUN.log" "$A/runs/$S/report.json" "$KIND" "$UNITS" "$SEED"')
swap("$O/curves/s$SEED.json", "$O/curves/$me.json", 2)
swap("good_export() {  # FILE STEP", "good_export() {  # FILE STEP UNITS"), swap("shape[2] == 512", "shape[2] == int(sys.argv[3])"), swap('" "$1" "$2" 2> /dev/null', '" "$1" "$2" "$3" 2> /dev/null')
swap('for step in "$BEST" "$STEPS"; do', 'for step in "$STEPS"; do')
swap('.npz" "$step"', '.npz" "$step" "$UNITS"', 2)
swap("export_s$SEED.log", "export_$me.log", 2)
swap('"$O"/logs/*_s"$SEED".log', '"$O"/logs/*_"$me".log'), swap('"$O/repeat_s$SEED.json"', '"$gate"')
swap("JOB DONE seed $SEED", "JOB DONE $me", 2)
t = t.replace("seed $SEED:", "$me:").replace("S415_", "S428_").replace("S428_BOXES=", "S415_BOXES=").replace("$S428_BOXES", "$S415_BOXES").replace('S428_BEST', 'S428_BEST')
import re

assert "BEST" not in t, [x for x in t.splitlines() if "BEST" in x]
assert not re.search(r"seed \$SEED", t.replace('unsupported seed $SEED', '')), [x for x in t.splitlines() if "seed $SEED" in x]
open("job_train428.sh", "w").write(t)
