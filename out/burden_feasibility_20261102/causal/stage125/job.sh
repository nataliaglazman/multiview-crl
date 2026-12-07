#!/bin/bash
# Stage 125 inside one CPU-only Run:ai job (rules in HANDOFF section 6, written 4 Dec about 15:05, before any result):
# stage 106's scanner audit (adni_audit.py as committed in 0965ed0, pinned beside this script) and each view's own scan
# statistics, read from the contrastive codes and charts, their twins, and both autoencoders. No training. Only
# audit.json (aggregates) is meant to leave the cluster; the charts' temporary exports stay in adni/stage125/.
#   bash out/burden_feasibility_20261102/stage125/job.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage125
X=$A/stage90
c20=adni_codebatch_predict1_c20_20k_s42
c16=adni_codebatch_predict1_c16_20k_s2
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$O/logs"
exec 9>"$O/job.lock"
flock -n 9
rm -f "$O/DONE"
echo "$(date '+%F %T') stage 125 on $(hostname)"
python "$D/stage125/nuisance.py" audit "$O/audit.json" --manifest "$A/bank_n4_64/manifest.csv" \
    --anchors "$A/stage105/anchors.csv" --bank "$A/bank_n4_64" \
    --codes "c20_s42=$X/c/exports/$c20.npz" "c16_s2=$X/c2/exports/$c16.npz" \
    "twin20=$A/stage112/floors/$c20.npz" "twin16=$A/stage112/floors/$c16.npz" \
    "ae64=$A/stage120/trained.npz" "ae64_untrained=$A/stage120/untrained.npz" \
    "ae16=$A/stage115b_autoencoder/trained.npz" "ae16_untrained=$A/stage115b_autoencoder/untrained.npz" \
    --charts "chart14=$X/c/charts/${c20}_u14.npz,$X/c/exports/$c20.npz" \
    "chart11=$X/c2/charts/${c16}_u11.npz,$X/c2/exports/$c16.npz" \
    --jobs 30 > "$O/logs/audit.log" 2>&1
if grep -qE '[0-9]{3}_S_[0-9]{4}' "$O/audit.json"; then echo "audit.json holds a subject ID"; exit 1; fi
echo DONE > "$O/DONE"
echo "$(date '+%F %T') stage 125 DONE"
