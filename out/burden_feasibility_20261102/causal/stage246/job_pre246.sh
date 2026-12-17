#!/bin/bash
# Stage 246's preprocessing (rules in causal/stage246/NOTES.md), one step per Run:ai CPU job; pre246.sh submits them
# with --exclude-node h1, h2 and h3 (the user, 17 Dec; pre246.sh also checks the node each job ran on). Run inside Run:ai from the checkout:
#   bash out/burden_feasibility_20261102/stage246/job_pre246.sh select            (preproc246 image)
#   bash out/burden_feasibility_20261102/stage246/job_pre246.sh chain I N W       (preproc246 image)
#   bash out/burden_feasibility_20261102/stage246/job_pre246.sh bank W            (multiview-crl image)
# Every step ends with a line "stage 246 STEP DONE" or "stage 246 STEP FAILED" and exits 0, so a crash shows in the log
# rather than as a silent Run:ai retry. Per-person files stay under adni/stage246/extra/ on the cluster.
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage246
X=$D/stage246/extra246.py
REF=$A/bank_n4_96
STEP=${1:?usage: job_pre246.sh select | chain I N W | bank W}
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$O/extra/logs"
finish() { echo "$(date '+%F %T') stage 246 $1 $2"; exit 0; }
echo "$(date '+%F %T') stage 246 $* on $(hostname); extra246.py $(sha256sum "$X" | cut -c1-12)"
case "$STEP" in
select)
    /usr/bin/python3 "$X" select "$O/extra" --manifest "$REF/manifest.csv" --visit1 "$O/visit1_image_ids.csv" \
        || finish select "FAILED: extra246.py select exit $?"
    finish select DONE ;;
chain)
    I=${2:?shard} N=${3:?shards} W=${4:?workers}
    [ -s "$O/extra/selection.csv" ] || finish "chain $I" "FAILED: no selection.csv"
    /usr/bin/python3 "$X" chain "$O/extra" --shard "$I" --of "$N" --workers "$W" \
        --template "$O/icbm_avg_152_t1_tal_lin.nii" || finish "chain $I" "FAILED: extra246.py chain exit $?"
    finish "chain $I" DONE ;;
bank)
    W=${2:?workers}
    export PYTHONPATH=$D/stage246:$D:out/regional_pilot_20261028/shim:.
    # the image has no SimpleITK (N4): the user site on /nfs that the bank's own N4 used (2.5.8; stage 227's note)
    export PYTHONUSERBASE=${PYTHONUSERBASE:-/nfs/home/nglazman/.pyuser/py312}
    python -c "import adni_bank, residual, SimpleITK
print('bank modules', adni_bank.__file__, residual.__file__, 'SimpleITK', SimpleITK.Version_VersionString())" \
        || finish bank "FAILED: imports"
    python "$X" bank "$O/extra" --reference "$REF" --workers "$W" || finish bank "FAILED: extra246.py bank exit $?"
    # The PC's residual_bank.py (with --frozen-from), copied into stage246/: the cluster's older copy lacks the option.
    BANK_WORKERS=$W python "$D/stage246/residual_bank.py" "$O/extra/bank" t1 flair --frozen-from "$REF" \
        > "$O/extra/logs/residual.log" 2>&1 || finish bank "FAILED: residual_bank.py exit $?"
    cat "$O/extra/logs/residual.log"
    for k in t1 flair; do  # the frozen scale must be the one the bank's own residuals used
        want=$(grep -m1 "^$k components 16 residual SD" "$A/bank_n4_96.residual.log")
        got=$(grep -m1 "^$k components 16 residual SD" "$O/extra/logs/residual.log")
        { [ -n "$want" ] && [ "$want" = "$got" ]; } || finish bank "FAILED: frozen $k scale '$got' is not the bank's '$want'"
    done
    echo "the frozen residual scales are the bank's"
    python "$X" gates "$O/extra" --reference "$REF" --manifest "$REF/manifest.csv" \
        || finish bank "FAILED: extra246.py gates exit $?"
    finish bank DONE ;;
*)
    finish "$STEP" "FAILED: unknown step" ;;
esac
