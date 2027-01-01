#!/bin/bash
set -Eeu -o pipefail
trap 'echo "$(date -u) JOB FAILED at line $LINENO"; exit 0' ERR
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni H=$D/stage475 O=$A/stage475 B=$A/stage462
x=$1 seed=$2
[[ $x =~ ^(0|1|2|4)$ && $seed =~ ^(42|1|2)$ ]]
me=x${x}_s$seed
(cd "$H" && sha256sum --quiet -c probe.sha256 && sha256sum --quiet -c train.sha256)
(cd "$D" && sha256sum --quiet -c stage462/deps.sha256)
(cd "$D/stage462" && sha256sum --quiet -c train.sha256)
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
export S415_BOXES=$A/stage212/parcels212.npz
export PYTHONPATH=$H:$D/stage420:$D/stage415:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM
steps=20000 every=2000 rebuild=500 save=1000 batches=20
if [[ ${TRIAL475:-} == synthetic ]]; then
    steps=100 every=10 rebuild=50 save=50 batches=2
    export S420_NEAR=5
else
    [[ $(sha256sum "$S415_BOXES" | cut -c1-12) == 9d7f0db99139 ]]
    nvidia-smi --query-gpu=name --format=csv,noheader | grep V100
fi
mkdir -p "$O"/{logs,ckpt,runs,exports,curves,aside,gradients}
if [[ -s "$O/DONE_$me" ]]; then echo "JOB DONE $me already"; exit 0; fi
echo "$(date -u) START $me"
n=adni_n4_96_codebatch_predict0_ e=c512_20k_j1p5
settings=$(python "$H/train475.py" settings "$x" "$B" "$seed" "$steps")
base=${n}${e}_aerecon_scanonly_s$seed
run=${n}r475x${x}_own256share_${e}_aerecon_scanonly_s$seed
log=$O/logs/$me.log
echo "$(date -u) TRAIN $me $settings"
HEADER="$me $settings" PY=python bash "$D/stage301/run_resumable.sh" "$log" "$O/runs/$run" "$O/aside" -- \
    python "$H/train475.py" train "$x" "$B" "$A/bank_n4_96" "$O/runs/$run" cold "$steps" "$every" \
    --pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 \
    --code-batches "$rebuild" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed "$seed" --jitter 1.5 --recon-only --resume-every "$save"
grep -qx DONE "$log"
grep -qF "weight $settings" "$log"
python "$D/stage420/whole420.py" check "$O/runs/$run/report.json" "$log" "$A/runs/$base/report.json" "$seed" "$steps" "$every" "$settings" "$O/curves/$me.json"
python "$H/train475.py" check "$B" "$seed" "$x" "$steps" "$O/curves/$me.json" "$log"
if [[ $x != 0 ]]; then
    python "$H/gradients475.py" "$O/runs/$run" "$O/gradients/$me.json" "$seed" "$x" "$batches"
fi
name=${run}_step$(printf %05d "$steps")
mkdir -p "$O/ckpt/$name"
cp "$O/runs/$run/report.json" "$O/ckpt/$name/report.json"
ln -sfn "$(realpath "$O/runs/$run")/model_$(printf %05d "$steps").pt" "$O/ckpt/$name/model.pt"
tmp=$(mktemp -d "$O/exports/new.$me.XXXXXXXX")
PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python "$D/stage228/export228.py" "$tmp" "$O/ckpt/$name" > "$O/logs/export_$me.log" 2>&1
python "$D/stage462/check.py" "$tmp/$name.npz" "$steps"
mv "$tmp/$name.npz" "$O/exports/"
sha256sum "$O/exports/$name.npz" > "$O/DONE_$me.new"
mv "$O/DONE_$me.new" "$O/DONE_$me"
echo "$(date -u) JOB DONE $me"
