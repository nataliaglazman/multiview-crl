#!/bin/bash
# One training job. The exit marker distinguishes application failure from a cluster interruption.
set -Eeu -o pipefail
trap 'echo "$(date -u) JOB FAILED at line $LINENO"; exit 0' ERR
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni H=$D/stage462 O=$A/stage462
arm=$1 seed=$2
[[ $arm =~ ^(auto|local)$ && $seed =~ ^(42|1|2)$ ]]
me=${arm}_s$seed
(cd "$H" && sha256sum --quiet -c train.sha256)
(cd "$D" && sha256sum --quiet -c stage462/deps.sha256)
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
export S415_BOXES=$A/stage212/parcels212.npz
export PYTHONPATH=$H:$D/stage420:$D/stage415:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM
steps=20000 every=2000 rebuild=500 save=1000 batches=20
if [[ ${TRIAL462:-} == synthetic ]]; then
    steps=100 every=10 rebuild=50 save=50 batches=2
    export S420_NEAR=5
else
    [[ $(sha256sum "$S415_BOXES" | cut -c1-12) == 9d7f0db99139 ]]
    nvidia-smi --query-gpu=name --format=csv,noheader | grep V100
fi
mkdir -p "$O"/{logs,ckpt,runs,exports,curves,aside}
if [[ -s "$O/DONE_$me" ]]; then echo "JOB DONE $me already"; exit 0; fi
echo "$(date -u) START $me"
n=adni_n4_96_codebatch_predict0_ e=c512_20k_j1p5
ref=${n}own256w4_${e}_aeenc_scanonly_s$seed
cal=$O/share_s$seed.json
flags=()
if [[ $arm == auto ]]; then
    if [[ ! -s $cal ]]; then
        python "$H/train462.py" measure "$A/runs/$ref" "$cal.new" "$seed" "$batches" > "$O/logs/share_s$seed.log" 2>&1
        mv "$cal.new" "$cal"
    fi
    settings="own scan, second look, reconstruction, schedule $(sha256sum "$cal" | cut -c1-16)"
    base=${n}${e}_aerecon_scanonly_s$seed
    run=${n}auto462_own256share_${e}_aerecon_scanonly_s$seed
    flags+=(--recon-only)
else
    settings="own scan, second look, local only, weight 4.0"
    base=${n}${e}_aeenc_scanonly_s$seed
    run=${n}local462_own256w4_${e}_aeenc_scanonly_s$seed
fi
log=$O/logs/$me.log
echo "$(date -u) TRAIN $me $settings"
HEADER="$me $settings" PY=python bash "$D/stage301/run_resumable.sh" "$log" "$O/runs/$run" "$O/aside" -- \
    python "$H/train462.py" train "$arm" "$cal" "$A/bank_n4_96" "$O/runs/$run" cold "$steps" "$every" \
    --pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 \
    --code-batches "$rebuild" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed "$seed" --jitter 1.5 "${flags[@]}" --resume-every "$save"
grep -qx DONE "$log"
grep -qF "weight $settings" "$log"
python "$D/stage420/whole420.py" check "$O/runs/$run/report.json" "$log" "$A/runs/$base/report.json" "$seed" "$steps" "$every" "$settings" "$O/curves/$me.json"
python "$H/check.py" "$O/curves/$me.json" "$A/runs/$ref/report.json" "$log" "$arm" "$steps"
name=${run}_step$(printf %05d "$steps")
mkdir -p "$O/ckpt/$name"
cp "$O/runs/$run/report.json" "$O/ckpt/$name/report.json"
ln -sfn "$(realpath "$O/runs/$run")/model_$(printf %05d "$steps").pt" "$O/ckpt/$name/model.pt"
tmp=$(mktemp -d "$O/exports/new.$me.XXXXXXXX")
PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python "$D/stage228/export228.py" "$tmp" "$O/ckpt/$name" > "$O/logs/export_$me.log" 2>&1
python "$H/check.py" "$tmp/$name.npz" "$steps"
mv "$tmp/$name.npz" "$O/exports/"
sha256sum "$O/exports/$name.npz" > "$O/DONE_$me.new"
mv "$O/DONE_$me.new" "$O/DONE_$me"
echo "$(date -u) JOB DONE $me"
