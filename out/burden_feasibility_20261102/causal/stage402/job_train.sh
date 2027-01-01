#!/usr/bin/env bash
# From the cluster checkout root. Each invocation trains one seed, even after preemption.
set -euo pipefail
D=out/burden_feasibility_20261102
H=$D/stage402
A=$D/adni
O=$A/stage402
seed=${1:?seed}
case "$seed" in 42|1|2) ;; *) exit 2 ;; esac
run=$O/local402_s$seed
log=$O/train_s$seed.log
mkdir -p "$O/exports"
exec >> "$log" 2>&1
echo "$(date -u) start seed $seed"
trap 'echo "FAILED s$seed line $LINENO"' ERR
[ ! -f "$O/DONE_s$seed" ] || exit 0
(cd "$H" && sha256sum -c --quiet train.sha256)
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$H:$D/stage276:$D/stage90:$D:out/regional_pilot_20261028/shim:.
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c 'import torch; assert torch.cuda.is_available()'
python "$H/build402.py" "$D/stage276/warm.py" "$H/train402_s$seed.py"
# If a pod moved before the first complete checkpoint, preserve the partial folder.
if [ ! -f "$O/TRAINED_s$seed" ]; then
    if [ -d "$run" ] && [ ! -f "$run/resume.pt" ]; then
        mv "$run" "${run}_interrupted_$(date +%s)"
    fi
    if [ -f "$run/resume.pt" ] && python -c 'import sys,torch; sys.exit(int(torch.load(sys.argv[1], map_location="cpu", weights_only=False)["step"] != 20000))' "$run/resume.pt"; then
        echo "training already at final step"
    else
        python "$H/train402_s$seed.py" "$A/bank_n4_192" "$run" cold 20000 2000 \
            --pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce \
            --predict-weight 0 --content-units 512 --code-batches 500 --code-neighbours 31 --keep-checkpoints \
            --backbone ae --cut-residual --resume --fifth-conv --seed "$seed"
    fi
    test -s "$run/model_20000.pt"
    touch "$O/TRAINED_s$seed"
fi
# Export in a separate folder so interruption cannot leave a partial file in exports.
temp=$(mktemp -d "$O/export_s$seed.XXXXXXXX")
python "$D/stage276/export276.py" "$temp" "$run"
mv "$temp/local402_s$seed.npz" "$O/exports/"
echo "$(date -u) DONE s$seed"
touch "$O/DONE_s$seed"
