"""Writes stage 443's three job scripts: the training job from stage 421's and 428's steps, the first job (rehearsal, saved codes), and the scoring job from stage 428's list of checked files.   python make_jobs443.py"""
import hashlib

sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:12]
pairs = lambda files: " ".join(f"{f}:{sha('../' + f)}" for f in files) + " stage90/adni_width.py:04369a9e05ec"
HELP = ["stage443/NOTES.md", "stage443/export443.py", "stage421/boxes421.npz", "stage406/export406.py", "stage400/export400.py", "stage384/export384.py"]
TOP = '''set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=${S443_ADNI:-$D/adni} H=$D/stage443
O=$A/stage443
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
'''
CHECK = '''    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
LOOK=$H:$D/stage406:$D/stage400:$D/stage384:$D:$SHIM
'''
train = '''#!/bin/bash
# Stage 443 (rules: causal/stage443/NOTES.md) inside one Run:ai V100 of 32 GB: one network at 1 mm with UNITS numbers a scan. Trained by the unchanged programs of stage 276 (one match) or 421 (with small matches).
#   bash out/burden_feasibility_20261102/stage443/job_train443.sh KIND UNITS SEED      KIND: one or small
# Gate P (once for each kind and seed: the first 500 steps of the saved 512-number run come out again); gate M (its seconds a step: the run must fit the time left); the run (saved every 1,000 steps: a pod that
# starts again goes on from there); gate T; its codes at step 20,000; the averages of its 8 mm layer (only kept). At most 26,700 s of a graphics card over all its starts. Written by make_jobs443.py.
# Always exits 0 (Run:ai would start the pod again); the last line says how it ended. S443_* shorten a test on made-up scans; no job sets them.
''' + TOP + '''BANK=$A/bank_n4_192 STEPS=${S443_STEPS:-20000} EVERY=${S443_EVERY:-2000} REBUILD=${S443_REBUILD:-500} LIMIT=${S443_LIMIT:-26700}
KIND=${1:?KIND} UNITS=${2:?UNITS} SEED=${3:?SEED}
case "$SEED" in 42|1|2) ;; *) stop "unsupported seed $SEED" ;; esac
case "$KIND-$UNITS" in small-64|small-128|small-256|small-1024|one-1024) ;; *) stop "unsupported network $KIND $UNITS" ;; esac
export S421_BOXES=${S443_BOXFILE:-$D/stage421/boxes421.npz}
case "$KIND" in
    one) MID= WAY=(stage276/warm.py) FIRST=$D/stage276 ;;
    small) MID=small256w4_ WAY=(stage421/whole421.py train 4) FIRST=$D/stage421:$D/stage415 ;;
esac
me=${KIND}_c${UNITS}_s$SEED
for pair in ''' + pairs([*HELP, "stage443/check443.py", "stage421/local421.py", "stage421/warm.py", "stage421/whole421.py", "stage415/local415.py", "stage276/warm.py", "stage276/export276.py"]) + '''; do
''' + CHECK + '''[ "$(sha256sum "$S421_BOXES" | cut -c1-12)" = "${S443_BOXES_SHA:-c991a818952a}" ] || stop "other boxes than stage 212's at 1 mm"
TRAIN_PATH=$FIRST:$D/stage90:$D:$SHIM
mkdir -p "$O"/{logs,ckpt,exports,curves,repeat} "$A"/{runs,logs,preempted}
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 443, $me on $(hostname); gpu $gpu"
[ -e "$O/DONE_$me" ] && { echo "$(date '+%F %T') JOB DONE $me (done before this start)"; exit 0; }
mem=$(sed -nE 's/.*, ([0-9]+) MiB.*/\\1/p' <<< "$gpu"); [ -z "$mem" ] || [ "$mem" -ge 30000 ] || stop "$me: a card of $mem MiB is too small"
used=$(cat "$O/seconds_$me" 2> /dev/null || echo 0); used=${used:-0}
left() { echo $((LIMIT - used - SECONDS)); }
(while sleep 10; do echo $((used + SECONDS)) > "$O/seconds_$me.new" && mv "$O/seconds_$me.new" "$O/seconds_$me"; done) & clock=$!
trap 'kill $clock 2> /dev/null' EXIT
[ "$(left)" -gt 60 ] || stop "$me: its $LIMIT s of graphics card are used up"
RUN=adni_n4_192_codebatch_predict0_${MID}c${UNITS}_20k_j3_aeenc5_scanonly_s$SEED
S=${RUN/_c${UNITS}_/_c512_}; S=${S/${MID}c${UNITS}_/${MID}c512_}      # the saved partner with 512 numbers: stage 276's or stage 421's run
LOG=$A/logs/$RUN.log
FLAGS=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0
    --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --resume --fifth-conv --seed "$SEED")
trained() { grep -qax DONE "$1" 2> /dev/null && [ -e "$2/report.json" ]; }

old=$O/repeat/${S/_c512_20k_/_c512_500_}_for_c$UNITS oldlog=$O/logs/repeat_$me.log gate=$O/repeat_${KIND}_s$SEED.json
if [ ! -e "$gate" ] || ! grep -q '"passes": true' "$gate"; then
    rm -rf "$old"
    PYTHONPATH=$TRAIN_PATH timeout "$(left)" python "$D/${WAY[0]}" "${WAY[@]:1}" "$BANK" "$old" cold 500 500 "${FLAGS[@]}" --content-units 512 > "$oldlog" 2>&1
    trained "$oldlog" "$old" || stop "$me: the repeat did not finish: $(tail -n 1 "$oldlog" | cut -c1-160)"
    said=$(python "$H/check443.py" same "$A/logs/$S.log" "$A/runs/$S/report.json" "$oldlog" "$gate" 2>&1) || stop "$me: $said"
    echo "$(date '+%F %T') $said"
    pace=$(grep -a 's/step' "$oldlog" | tail -n 1 | grep -oE '[0-9.]+s/step' | tr -d 's/tep')
    echo "$(date '+%F %T') gate M: $pace s a step; $(grep -a '^most memory' "$oldlog")"
    python -c "import sys; sys.exit(float('$pace') * $STEPS + 900 > $(left))" || stop "$me: gate M: at $pace s a step the run does not fit the $(left) s left; nothing trained"
    rm -rf "$old"
fi

tries=0
until trained "$LOG" "$A/runs/$RUN"; do
    [ $tries -ge 2 ] && stop "$me: the trainer stopped twice: $(tail -n 1 "$LOG" | cut -c1-160)"
    [ "$(left)" -gt 60 ] || stop "$me: its $LIMIT s of graphics card are used up"
    tries=$((tries + 1))
    if [ -e "$A/runs/$RUN" ] && [ ! -e "$A/runs/$RUN/resume.pt" ]; then  # stopped before its first save
        P=$A/preempted/${RUN}_$(date +%m%d_%H%M%S); mkdir -p "$P"; mv "$A/runs/$RUN" "$P/"; [ -e "$LOG" ] && mv "$LOG" "$P/"
        echo "$(date '+%F %T') nothing saved yet: moved to $P; training from step 0"
    fi
    if [ -e "$A/runs/$RUN/resume.pt" ]; then echo "$(date '+%F %T') going on after the last save" | tee -a "$LOG"
    else echo "$(date '+%F %T') $RUN on $(hostname) ($gpu): ${WAY[*]} $BANK cold $STEPS $EVERY ${FLAGS[*]} --content-units $UNITS" > "$LOG"; fi
    PYTHONPATH=$TRAIN_PATH timeout "$(left)" python "$D/${WAY[0]}" "${WAY[@]:1}" "$BANK" "$A/runs/$RUN" cold "$STEPS" "$EVERY" "${FLAGS[@]}" --content-units "$UNITS" >> "$LOG" 2>&1
done
for line in '^fifth convolution: the map is' '^input: the scan alone' "code units $UNITS\\$"; do
    grep -qa "$line" "$LOG" || stop "$me: its log lacks: $line"
done
[ "$(grep -caE '^small matches: 256 boxes, 64 channels at 8 mm, .* weight 4.0' "$LOG")" -ge 1 ] && has=small || has=one
[ $has = "$KIND" ] || stop "$me: its log is of the other kind"
said=$(python "$H/check443.py" check "$A/runs/$RUN/report.json" "$LOG" "$A/runs/$S/report.json" "$KIND" "$UNITS" "$SEED" "$STEPS" "$EVERY" "$O/curves/$me.json" 2>&1) || stop "$me: gate T: $said"
echo "$(date '+%F %T') trained; $said"

good_export() {  # FILE
    [ -f "$1" ] && PYTHONPATH='' python -c "import json, sys, numpy as np
d = np.load(sys.argv[1]); m = json.loads(str(d['meta']))
sys.exit(not (m['step'] == $STEPS and d['code_train'].shape[2] == $UNITS and np.isfinite(d['code_test']).all()))" "$1" 2> /dev/null
}
name=${RUN}_step$STEPS
if ! good_export "$O/exports/$name.npz"; then
    rm -f "$O/exports/$name.npz"; mkdir -p "$O/ckpt/$name"
    cp "$A/runs/$RUN/report.json" "$O/ckpt/$name/report.json"
    ln -sfn "$(realpath "$A/runs/$RUN")/model_$(printf %05d "$STEPS").pt" "$O/ckpt/$name/model.pt"
    PYTHONPATH=$D/stage276:$D/stage90:$D:$SHIM python "$D/stage276/export276.py" "$O/exports" "$O/ckpt/$name" >> "$O/logs/export_$me.log" 2>&1
    good_export "$O/exports/$name.npz" || stop "$me: no good export: $(tail -n 1 "$O/logs/export_$me.log" | cut -c1-160)"
fi
rm -f "$A/runs/$RUN/resume.pt"
# only kept, in no rule: a failure here is said and stops nothing
S443_LIMIT=600 PYTHONPATH=$LOOK python "$H/export443.py" layer "$A" "$O" "$S421_BOXES" "$RUN" > "$O/logs/layer_$me.log" 2>&1
echo "$(date '+%F %T') $(tail -n 1 "$O/logs/layer_$me.log" | cut -c1-160)"
n=$(cat "$LOG" "$O"/logs/*_"$me".log "$O/curves/$me.json" "$gate" | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "$me: the logs hold a subject ID ($n lines)"
echo $((used + SECONDS)) > "$O/DONE_$me"
echo "$(date '+%F %T') JOB DONE $me, $((used + SECONDS)) s of graphics card in all"
'''
train = train.replace("S=${RUN/_c${UNITS}_/_c512_}; S=${S/${MID}c${UNITS}_/${MID}c512_}", "S=${RUN/_${MID}c${UNITS}_/_${MID}c512_}")
open("job_train443.sh", "w").write(train)

codes = '''#!/bin/bash
# Stage 443 (rules: causal/stage443/NOTES.md), the first job with a graphics card: the rehearsal (gate P for small matches, seed 42; 100 steps with 1,024 numbers), then the codes at step 20,000 of 18 saved
# 1 mm networks (stages 313 and 315). No network is trained beyond that. At most 3,600 s over all its starts. Files with one row a person stay in adni/stage443. Always exits 0. Written by make_jobs443.py.
''' + TOP + '''export S421_BOXES=${S443_BOXFILE:-$D/stage421/boxes421.npz}
for pair in ''' + pairs([*HELP, "stage443/check443.py", "stage421/local421.py", "stage421/warm.py", "stage421/whole421.py", "stage415/local415.py"]) + " " + " ".join(open("saved443.txt").read().split()) + '''; do
''' + CHECK + '''mkdir -p "$O"/{logs,repeat} || stop "no folder"
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 443, rehearsal and saved codes, on $(hostname); gpu $gpu"
[ -e "$O/DONE_first" ] && { echo "$(date '+%F %T') JOB DONE first (done before this start)"; exit 0; }
mem=$(sed -nE 's/.*, ([0-9]+) MiB.*/\\1/p' <<< "$gpu"); [ -z "$mem" ] || [ "$mem" -ge 30000 ] || stop "a card of $mem MiB is too small"
used=$(cat "$O/seconds_first" 2> /dev/null || echo 0); used=${used:-0}
left() { echo $((3600 - used - SECONDS)); }
(while sleep 10; do echo $((used + SECONDS)) > "$O/seconds_first.new" && mv "$O/seconds_first.new" "$O/seconds_first"; done) & clock=$!
trap 'kill $clock 2> /dev/null' EXIT
[ "$(left)" -gt 60 ] || stop "its 3,600 s of graphics card are used up"
FLAGS=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0
    --code-batches "${S443_REBUILD:-500}" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --resume --fifth-conv --seed 42)
try() { # UNITS STEPS: a run that is thrown away
    old=$O/repeat/first_small256w4_c$1_j3_s42 log=$O/logs/first_c$1.log; rm -rf "$old"
    PYTHONPATH=$D/stage421:$D/stage415:$D/stage90:$D:$SHIM timeout "$(left)" python "$D/stage421/whole421.py" train 4 "$A/bank_n4_192" "$old" cold "$2" "$2" "${FLAGS[@]}" --content-units "$1" > "$log" 2>&1
    grep -qax DONE "$log" || stop "$1 numbers: $2 steps did not finish: $(tail -n 1 "$log" | cut -c1-200)"
    rm -rf "$old"; echo "$(date '+%F %T') $1 numbers, $2 steps: $(grep -a 's/step' "$log" | tail -n 1 | cut -c1-120); $(grep -a '^most memory' "$log")"
}
S=adni_n4_192_codebatch_predict0_small256w4_c512_20k_j3_aeenc5_scanonly_s42 gate=$O/repeat_small_s42.json
if ! grep -q '"passes": true' "$gate" 2> /dev/null; then
    try 512 500
    said=$(python "$H/check443.py" same "$A/logs/$S.log" "$A/runs/$S/report.json" "$O/logs/first_c512.log" "$gate" 2>&1) || stop "$said"
    echo "$(date '+%F %T') $said"
fi
[ -e "$O/logs/first_c1024.log" ] && grep -qax DONE "$O/logs/first_c1024.log" || try 1024 100
S443_LIMIT=$(left) PYTHONPATH=$LOOK python "$H/export443.py" saved "$A" "$O" "$S421_BOXES" > "$O/logs/saved.log" 2>&1
tail -n 1 "$O/logs/saved.log" | grep -q '^CODES WRITTEN 18' || stop "$(tail -n 1 "$O/logs/saved.log" | cut -c1-300)"
[ "$(cat "$O"/logs/{saved,first_c512,first_c1024}.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)" = 0 ] || stop "a log holds a subject ID"
grep -a 'gate E' "$O/logs/saved.log"
echo $((used + SECONDS)) > "$O/DONE_first"
echo "$(date '+%F %T') JOB DONE first, $((used + SECONDS)) s of graphics card in all"
'''
open("job_first443.sh", "w").write(codes)

old = open("../stage428/job_score428.sh").read()
i = old.index("check $")
head = old[:i].replace("Stage 428 ", "Stage 443 ").replace("stage 428's make_score428.py", "make_jobs443.py").replace("stage428", "stage443")
head = head.replace('stop() {', 'SET=${1:?SET}; case "$SET" in 9|12|15) ;; *) echo "JOB FAILED: no set $SET"; exit 0 ;; esac\nstop() {', 1)
checks = [x for x in old.splitlines() if x.startswith(("check $", "check eval")) and not any(g in x for g in ("$H/", "$A/stage333/", "$A/stage344/", "$A/stage415/", "$A/stage420/"))]
checks += open("cluster_checks.txt").read().splitlines() + [f"check $H/{f} {sha(f)}" for f in ("NOTES.md", "read443.py")]
body = old[old.index('mkdir -p "$O/logs"'):old.index("for k in one small; do")].replace("stage 428", "stage 443").replace("'read428': 'stage428'", "'read443': 'stage443'").replace('$H/read428.py" "$1" "$O" --adni "$A"', '$H/read443.py" "$1" "$O" --adni "$A" --set "$SET"')
steps = '''case $SET in 9) want="small_c256 small_c1024 one_c1024" ;; 12) want="small_c64 small_c256 small_c1024 one_c1024" ;; 15) want="small_c64 small_c128 small_c256 small_c1024 one_c1024" ;; esac
[ -e "$O/DONE_first" ] || stop "the codes of the saved networks are not written"
for k in $want; do for s in 42 1 2; do [ -e "$O/DONE_${k}_s$s" ] || stop "${k}_s$s is not done"; done; done
step arms --jobs 14
step result
clean "$O"/{result,gate}.json "$O/rule.txt" "$O/measures.csv" "$O"/logs/*.log
echo "$(date '+%F %T') READING DONE"
step bias --jobs 10
step biasresult
clean "$O"/{bias,plot}.json "$O/bias.txt" "$O/measures.csv" "$O"/logs/*.log
echo "$(date '+%F %T') JOB DONE comparison"
'''
new = head + "\n".join(checks) + "\n" + body + steps
assert "428" not in new, [x for x in new.splitlines() if "428" in x]
open("job_score443.sh", "w").write(new)
