#!/bin/bash
# Stage 420 (rules: causal/stage420/NOTES.md) inside one Run:ai V100: one new network. The small matches of stage 415, answered by the same scan type.
#   bash out/burden_feasibility_20261102/stage420/job_train420.sh ARM SEED LOOK LIMIT      ARM: own (stage 333's job plus the matches, weight 4) or auto (stage 344's job plus the
#   matches, weight held so that their part of the gradient at the code is stage 415's own). LOOK: second or same. LIMIT: seconds of a graphics card over all its starts.
# Gate S (auto: the part, from stage 415's ten saved networks of this seed), gate P (weight 0 gives the partner's own first 500 steps), the run (saved every 1,000 steps), gate T, the codes.
# Always exits 0 (Run:ai would start the pod again); the last line says how it ended. S420_* shorten a test on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=${S420_ADNI:-$D/adni} BANK=${S420_BANK:-$D/adni/bank_n4_96}
STEPS=${S420_STEPS:-20000} EVERY=${S420_EVERY:-2000} SAVE=${S420_SAVE:-1000} REBUILD=${S420_REBUILD:-500}
H=$D/stage420 O=$A/stage420
ARM=${1:?ARM} SEED=${2:?SEED} LOOK=${3:?LOOK} LIMIT=${4:?LIMIT}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case "$SEED" in 42|1|2) ;; *) stop "unsupported seed $SEED" ;; esac
case "$LOOK" in second|same) ;; *) stop "unsupported look $LOOK" ;; esac
N=adni_n4_96_codebatch_predict0_ E=c512_20k_j1p5
case "$ARM" in
    own) S=${N}${E}_aeenc_scanonly_s$SEED RUN=${N}own256w4_${E}_aeenc_scanonly_s$SEED ONLY=() ;;
    auto) S=${N}${E}_aerecon_scanonly_s$SEED RUN=${N}own256share_${E}_aerecon_scanonly_s$SEED ONLY=(--recon-only) ;;
    *) stop "unsupported arm $ARM" ;;
esac
me=${ARM}_s$SEED
export S415_BOXES=$A/stage212/parcels212.npz
for pair in stage420/NOTES.md:6dfdabd8c3e0 stage420/local420.py:0cfa93ab9ce8 stage420/warm.py:554f7c5bbcae stage420/whole420.py:55bfdf07cc4f stage415/local415.py:97ef4359c192 stage333/whole333.py:6d8974e37ec5 \
    stage305/region305.py:502d51356a57 stage301/run_resumable.sh:66e1cef73170 stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe stage228/export228.py:e39d2e2c8bc3 stage90/adni_width.py:04369a9e05ec; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
[ "$(sha256sum "$S415_BOXES" | cut -c1-12)" = "${S420_BOXES_SHA:-9d7f0db99139}" ] || stop "other boxes than stage 212's"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
TRAIN_PATH=$H:$D/stage415:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM
mkdir -p "$O"/{logs,ckpt,exports,curves,repeat} "$A"/{runs,logs,preempted}
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 420, $me, $LOOK look, limit $LIMIT s, on $(hostname); gpu $gpu"
[ -e "$O/DONE_$me" ] && { echo "$(date '+%F %T') JOB DONE $me (done before this start)"; exit 0; }
used=$(cat "$O/seconds_$me" 2> /dev/null || echo 0); used=${used:-0}
left() { echo $((LIMIT - used - SECONDS)); }
(while sleep 10; do echo $((used + SECONDS)) > "$O/seconds_$me.new" && mv "$O/seconds_$me.new" "$O/seconds_$me"; done) & clock=$!
trap 'kill $clock 2> /dev/null' EXIT
[ "$(left)" -gt 60 ] || stop "$me: its $LIMIT s of graphics card are used up"
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512
    --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed "$SEED" --jitter 1.5 ${ONLY[@]+"${ONLY[@]}"})
trained() { grep -qax DONE "$1" 2> /dev/null && [ -e "$2/report.json" ]; }
passed() { [ -e "$1" ] && grep -q '"passes": true' "$1"; }

HOW=w4 SETTINGS="own scan, $LOOK look, weight 4.0"
if [ "$ARM" = auto ]; then
    if ! passed "$O/share_s$SEED.json"; then
        PYTHONPATH=$TRAIN_PATH timeout "$(left)" python "$H/whole420.py" share "$A/runs/${N}small256w4_${E}_aeenc_scanonly_s$SEED" "$O/share_s$SEED.json" > "$O/logs/share_s$SEED.log" 2>&1 \
            || stop "$me: gate S: $(tail -n 1 "$O/logs/share_s$SEED.log" | cut -c1-200)"
    fi
    passed "$O/share_s$SEED.json" || stop "$me: gate S"
    part=$(python -c "import json, sys; print(format(json.load(open(sys.argv[1]))['share'], '.6g'))" "$O/share_s$SEED.json") || stop "$me: no share"
    HOW="share=$part" SETTINGS="own scan, $LOOK look, share $part"
    echo "$(date '+%F %T') $me: the small matches' gradient at the code is held at $part times the main loss's"
fi

old=$O/repeat/$(sed -E 's/_own256(w4|share)_c512_20k_/_own256w0_c512_500_/' <<< "$RUN") oldlog=$O/logs/repeat_$me.log
if ! passed "$O/repeat_$me.json"; then
    rm -rf "$old"
    PYTHONPATH=$TRAIN_PATH timeout "$(left)" python "$H/whole420.py" train w0 "$LOOK" "$BANK" "$old" cold 500 500 "${FLAGS[@]}" > "$oldlog" 2>&1
    trained "$oldlog" "$old" || stop "$me: the repeat did not finish: $(tail -n 1 "$oldlog" | cut -c1-160)"
    said=$(PYTHONPATH=$TRAIN_PATH python "$H/whole420.py" same "$A/logs/$S.log" "$A/runs/$S/report.json" "$oldlog" "$O/repeat_$me.json" 2>&1) || stop "$me: $said"
    echo "$(date '+%F %T') $said"
fi

tries=0 status=0
until trained "$A/logs/$RUN.log" "$A/runs/$RUN"; do
    [ $tries -ge 2 ] && stop "$me: the trainer stopped twice (last status $status): $(tail -n 1 "$A/logs/$RUN.log" | cut -c1-160)"
    [ "$(left)" -gt 60 ] || stop "$me: its $LIMIT s of graphics card are used up"
    tries=$((tries + 1))
    HEADER="$(date '+%F %T') $RUN on $(hostname) ($gpu): whole420.py train $HOW $LOOK, stage420/warm.py $BANK cold $STEPS $EVERY ${FLAGS[*]} --resume-every $SAVE" \
        PYTHONPATH=$TRAIN_PATH PY=python \
        timeout "$(left)" bash "$D/stage301/run_resumable.sh" "$A/logs/$RUN.log" "$A/runs/$RUN" "$A/preempted" -- \
        python "$H/whole420.py" train "$HOW" "$LOOK" "$BANK" "$A/runs/$RUN" cold "$STEPS" "$EVERY" "${FLAGS[@]}" --resume-every "$SAVE"
    status=$?
done
for line in '^whole scans, .* shifts of up to 1.5 voxels' '^input: the scan alone' "^small matches: .* weight $SETTINGS"; do
    grep -qa "$line" "$A/logs/$RUN.log" || stop "$me: its log lacks: $line"
done
said=$(PYTHONPATH=$TRAIN_PATH python "$H/whole420.py" check "$A/runs/$RUN/report.json" "$A/logs/$RUN.log" "$A/runs/$S/report.json" "$SEED" "$STEPS" "$EVERY" "$SETTINGS" "$O/curves/$me.json" 2>&1) || stop "$me: gate T: $said"
echo "$(date '+%F %T') trained; $said"

good_export() {  # FILE STEP
    [ -f "$1" ] && PYTHONPATH='' python -c "import json, sys, numpy as np
d = np.load(sys.argv[1]); m = json.loads(str(d['meta']))
sys.exit(not (m['step'] == int(sys.argv[2]) and d['code_train'].shape[2] == 512 and np.isfinite(d['code_test']).all()))" "$1" "$2" 2> /dev/null
}
name=${RUN}_step$(printf %05d "$STEPS")
if ! good_export "$O/exports/$name.npz" "$STEPS"; then
    rm -f "$O/exports/$name.npz"; mkdir -p "$O/ckpt/$name"
    cp "$A/runs/$RUN/report.json" "$O/ckpt/$name/report.json"
    ln -sfn "$(realpath "$A/runs/$RUN")/model_$(printf %05d "$STEPS").pt" "$O/ckpt/$name/model.pt"
    PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python "$D/stage228/export228.py" "$O/exports" "$O/ckpt/$name" >> "$O/logs/export_$me.log" 2>&1
    good_export "$O/exports/$name.npz" "$STEPS" || stop "$me: no good export: $(tail -n 1 "$O/logs/export_$me.log" | cut -c1-160)"
fi
n=$(cat "$A/logs/$RUN.log" "$O"/logs/*_"$me".log "$O/curves/$me.json" "$O"/share_s*.json "$O/repeat_$me.json" 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "$me: the logs hold a subject ID ($n lines)"
echo $((used + SECONDS)) > "$O/seconds_$me"; cp "$O/seconds_$me" "$O/DONE_$me"
echo "$(date '+%F %T') JOB DONE $me, $((used + SECONDS)) s of graphics card in all; $(grep -a 's/step' "$A/logs/$RUN.log" | tail -n 1 | grep -oE '[0-9.]+s/step')"
