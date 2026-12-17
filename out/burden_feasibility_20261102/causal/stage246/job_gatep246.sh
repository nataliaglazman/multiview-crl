#!/bin/bash
# Stage 246, gate P (correction 3, 17 Dec): the route check on 20 bank training people's own visit-1 scans, stored on
# the PC and copied by gatep246.sh into adni/stage246/gate_p_raw/<subject>/{t1,flair}.nii (never training rows).
#   bash out/burden_feasibility_20261102/stage246/job_gatep246.sh draw         (preproc246 image)
#   bash out/burden_feasibility_20261102/stage246/job_gatep246.sh chain W      (preproc246 image)
#   bash out/burden_feasibility_20261102/stage246/job_gatep246.sh bank W       (multiview-crl image)
#   bash out/burden_feasibility_20261102/stage246/job_gatep246.sh gates        (multiview-crl image; correction 4)
# draw: the 20 people (extra246.py gate_p_draw; their IDs stay on the cluster). chain: the extra rows' chain on their
# files (its logs named apart: chain_failures_gate_p_0.tsv, selftest_gate_p_0/). bank: the gate-P bank (gate_p/; no
# residuals: gate P reads the bank arrays) and gates P and E read again into gates.json. The job always exits 0 (Run:ai
# retries a non-zero exit silently); its last line says DONE or FAILED. A separate script from job_pre246.sh, which
# running jobs still read.
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage246
X=$D/stage246/extra246.py
REF=$A/bank_n4_96
SEL=selection_gate_p.csv
STEP=${1:?usage: job_gatep246.sh draw | chain W | bank W | gates}
finish() { echo "$(date '+%F %T') stage 246 gate P $1 $2"; exit 0; }
echo "$(date '+%F %T') stage 246 gate P $STEP on $(hostname); extra246.py $(sha256sum "$X" | cut -c1-12)"
case "$STEP" in
draw)
    [ -e "$O/extra/$SEL" ] && finish draw "FAILED: $O/extra/$SEL exists already"
    /usr/bin/python3 "$X" gate_p_draw "$O/extra" --manifest "$REF/manifest.csv" --visit1 "$O/visit1_image_ids.csv" \
        --raw "$O/gate_p_raw" || finish draw "FAILED: extra246.py gate_p_draw exit $?"
    finish draw DONE ;;
chain)
    W=${2:?workers}
    [ -f "$O/extra/$SEL" ] || finish chain "FAILED: no $O/extra/$SEL (the draw first)"
    missing=0
    while IFS=, read -r _ _ _ _ _ t1 flair _; do  # selection columns: purpose,folder,sub,ses,rid,t1,flair,...
        for f in "$t1" "$flair"; do [ -s "$f" ] || missing=$((missing + 1)); done
    done < <(tail -n +2 "$O/extra/$SEL" | tr -d '\r')
    [ "$missing" = 0 ] || finish chain "FAILED: $missing of the gate-P files are missing from $O/gate_p_raw"
    /usr/bin/python3 "$X" chain "$O/extra" --selection "$SEL" --shard 0 --of 1 --workers "$W" \
        --template "$O/icbm_avg_152_t1_tal_lin.nii" || finish chain "FAILED: extra246.py chain exit $?"
    finish chain DONE ;;
bank)
    W=${2:?workers}
    export PYTHONPATH=$D/stage246:$D:out/regional_pilot_20261028/shim:.
    # the image has no SimpleITK (N4): the user site on /nfs that the bank's own N4 used (2.5.8; stage 227's note)
    export PYTHONUSERBASE=${PYTHONUSERBASE:-/nfs/home/nglazman/.pyuser/py312}
    python -c "import adni_bank, SimpleITK
print('bank module', adni_bank.__file__, 'SimpleITK', SimpleITK.Version_VersionString())" || finish bank "FAILED: imports"
    [ -f "$O/extra/gates.json" ] || finish bank "FAILED: no gates.json (the extra bank's step first)"
    [ -e "$O/extra/gate_p" ] && finish bank "FAILED: $O/extra/gate_p exists already"
    python "$X" bank "$O/extra" --reference "$REF" --workers "$W" --selection "$SEL" \
        || finish bank "FAILED: extra246.py bank exit $?"
    python "$X" gates "$O/extra" --reference "$REF" --manifest "$REF/manifest.csv" \
        || finish bank "FAILED: extra246.py gates exit $?"
    finish bank DONE ;;
gates)
    # correction 4 (17 Dec about 15:30): gates P and E read again from the same gate-P bank by the corrected gate_p;
    # the earlier gates.json is kept beside it
    export PYTHONPATH=$D/stage246:$D:out/regional_pilot_20261028/shim:.
    export PYTHONUSERBASE=${PYTHONUSERBASE:-/nfs/home/nglazman/.pyuser/py312}
    python -c "import numpy; print('numpy', numpy.__version__)" || finish gates "FAILED: imports"
    [ -f "$O/extra/gate_p/manifest.csv" ] || finish gates "FAILED: no gate-P bank"
    [ -f "$O/extra/gates.json" ] || finish gates "FAILED: no gates.json to keep"
    cp -p "$O/extra/gates.json" "$O/extra/gates.json.before_correction4" || finish gates "FAILED: cannot keep gates.json"
    python "$X" gates "$O/extra" --reference "$REF" --manifest "$REF/manifest.csv" \
        || finish gates "FAILED: extra246.py gates exit $?"
    finish gates DONE ;;
*)
    finish "$STEP" "FAILED: unknown step" ;;
esac
