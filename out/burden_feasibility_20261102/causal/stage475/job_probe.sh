#!/bin/bash
# Reuse the three original full-strength runs on one card.
set -Eeu -o pipefail
trap 'echo "$(date -u) PROBE FAILED on line $LINENO"; exit 1' ERR
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni H=$D/stage475 O=$A/stage475
(cd "$H" && sha256sum --quiet -c probe.sha256)
(cd "$D" && sha256sum --quiet -c stage462/deps.sha256)
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
export S415_BOXES=$A/stage212/parcels212.npz
export PYTHONPATH=$H:$D/stage420:$D/stage415:$D/stage333:$D/stage305:$D/stage90:$D:out/regional_pilot_20261028/shim:.
mkdir -p "$O/gradients"
seeds="42 1 2" batches=20
if [[ ${TRIAL475:-} == synthetic ]]; then
    seeds=42 batches=2
    export S420_NEAR=5
else
    [[ $(sha256sum "$S415_BOXES" | cut -c1-12) == 9d7f0db99139 ]]
    nvidia-smi --query-gpu=name --format=csv,noheader | grep V100
fi
for s in $seeds; do
    sha256sum --quiet -c "$A/stage462/DONE_auto_s$s"
    dest="$O/gradients/x8_s$s.json"
    if [[ ! -s "$dest" ]]; then
        run="$A/stage462/runs/adni_n4_96_codebatch_predict0_auto462_own256share_c512_20k_j1p5_aerecon_scanonly_s$s"
        python "$H/gradients475.py" "$run" "$dest" "$s" 8 "$batches"
    fi
done
echo "$(date -u) PROBE DONE"
