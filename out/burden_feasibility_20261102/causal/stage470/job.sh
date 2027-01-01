#!/bin/bash
set -Eeuo pipefail
trap 'echo "$(date -u) JOB FAILED ${arm:-init} at line $LINENO"; exit 0' ERR
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni H=$D/stage470 O=$A/stage470
mode=$1 seed=$2
[[ $mode =~ ^(pair|local)$ && $seed =~ ^(42|1|2)$ ]]
(cd "$H" && sha256sum --quiet -c train.sha256)
(cd "$D" && sha256sum --quiet -c stage470/deps.sha256)
export S421_BOXES=$D/stage421/boxes421.npz
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 THREADS=8 PYTHONWARNINGS=ignore
steps=20000 every=2000 rebuild=500
if [[ ${TRIAL470:-} == synthetic ]]; then
    steps=100 every=10 rebuild=50
else
    [[ $(sha256sum "$S421_BOXES" | cut -c1-12) == c991a818952a ]]
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | grep -E 'V100.*3[0-9]{4} MiB'
fi
mkdir -p "$O"/{compiled,curves,runs,logs,ckpt,exports}
echo "$(date -u) START $mode $seed"
SHIM=out/regional_pilot_20261028/shim:.
base=adni_n4_192_codebatch_predict0_
end=c512_20k_j3
cal=$O/share_s$seed.json
arms=(local)
if [[ $mode == pair ]]; then arms=(contrast auto); fi
for arm in "${arms[@]}"; do
    id=${arm}_s$seed
    if [[ -s $O/DONE_$id ]]; then sha256sum --quiet -c "$O/DONE_$id"; continue; fi
    echo "$(date -u) ARM $id"
    suffix=aeenc5 extra=()
    if [[ $arm == auto ]]; then
        suffix=aerecon5 extra=(--recon-only --one-scan-type-at-a-time)
        test -s "$cal"
    fi
    parent=$A/runs/${base}${end}_${suffix}_scanonly_s$seed
    run=${base}${arm}470_${end}_${suffix}_scanonly_s$seed
    log=$O/logs/$id.log dir=$O/runs/$run
    py=$O/compiled/$id
    python "$H/build.py" "$D" "$py" "$arm"
    export PYTHONPATH=$py:$H:$D/stage464:$D/stage427:$D/stage415:$D/stage90:$D:$SHIM
    if ! { grep -qx DONE "$log" 2>/dev/null && test -s "$dir/report.json"; }; then
        if [[ -d $dir && ! -s $dir/resume.pt ]]; then
            old=$(mktemp -d "$O/runs/incomplete.$id.XXXXXXXX")
            mv "$dir" "$old/"
            if [[ -e $log ]]; then mv "$log" "$old/"; fi
        fi
        python "$H/train470.py" "$arm" "$seed" "$cal" "$A/bank_n4_192" "$dir" cold "$steps" "$every" \
          --pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 \
          --content-units 512 --code-batches "$rebuild" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual \
          --resume --fifth-conv --seed "$seed" "${extra[@]}" >> "$log" 2>&1
    fi
    grep -qx DONE "$log"
    python "$H/check.py" "$arm" "$seed" "$dir/report.json" "$parent/report.json" "$log" "$O/curves/$id.json" "$steps"
    name=${run}_step$steps
    mkdir -p "$O/ckpt/$name"
    cp "$dir/report.json" "$O/ckpt/$name/report.json"
    ln -sfn "$(realpath "$dir")/model_$(printf %05d "$steps").pt" "$O/ckpt/$name/model.pt"
    tmp=$(mktemp -d "$O/exports/new.$id.XXXXXXXX")
    PYTHONPATH=$D/stage276:$D/stage90:$D:$SHIM python "$D/stage276/export276.py" "$tmp" "$O/ckpt/$name" > "$O/logs/export_$id.log" 2>&1
    python "$H/export_check.py" "$tmp/$name.npz" "$steps"
    mv "$tmp/$name.npz" "$O/exports/"
    if [[ $arm == contrast ]]; then
        python "$H/train470.py" measure "$seed" "$cal" "$dir" > "$O/logs/share_s$seed.log" 2>&1
        grep -q 'REFERENCE PASSES' "$O/logs/share_s$seed.log"
    fi
    sha256sum "$O/exports/$name.npz" > "$O/DONE_$id.new"
    mv "$O/DONE_$id.new" "$O/DONE_$id"
    echo "$(date -u) FINISHED $id"
done
echo "$(date -u) JOB DONE $mode $seed"
