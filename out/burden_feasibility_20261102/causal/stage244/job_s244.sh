#!/bin/bash
# Stage 244's scorer inside one CPU-only Run:ai job (rules in causal/stage244/NOTES.md, with correction 1): stage 150's
# fifteen 2 mm codes read by score244.py on stage 107's route: on the held-out subjects, each view's TwoNN against the
# views' mean, the disagreement's participation ratio and neighbour agreement, and the described statistics; per width
# the cross-seed size correlation (subjects matched by ID in memory). Nothing per subject is written: score.json holds
# per-code and per-width numbers only and is checked for a subject ID before the job ends; it and the log are the only
# files meant to leave the cluster. The job always exits 0; its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage244/job_s244.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage244
fail() { echo "$(date '+%F %T') stage 244 FAILED: $1"; exit 0; }
export PYTHONPATH=$D/stage244:$D/stage107:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "$(date '+%F %T') stage 244 score on $(hostname); $(nproc) CPUs visible"
mkdir -p "$O" || fail "cannot make adni/stage244"
[ -e "$O/score.json" ] && fail "adni/stage244/score.json already exists"
for f in bank_n4_64/manifest.csv stage105/anchors.csv; do [ -s "$A/$f" ] || fail "missing $f"; done
codes=()
for U in 32 64 128 512 1024; do
    for S in 42 1 2; do
        p=$A/stage150/c$U/exports/adni_n4_96_codebatch_predict1_c${U}_20k_j3_s$S.npz
        [ -s "$p" ] || fail "missing stage 150 export c$U s$S"
        codes+=("2mm_c${U}_s$S=$p")
    done
done
echo "$(date '+%F %T') ${#codes[@]} codes to read"
python -c "import score244, adni_purepy, numpy
assert '/stage244/' in score244.__file__ and '/stage107/' in adni_purepy.__file__, (score244.__file__, adni_purepy.__file__)
print('modules as expected; numpy', numpy.__version__)" || fail "modules"
python "$D/stage244/score244.py" score "$O/score.json.part" --manifest "$A/bank_n4_64/manifest.csv" \
    --anchors "$A/stage105/anchors.csv" --codes "${codes[@]}" --jobs 5 || fail "the scorer exited with status $?"
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/score.json.part"; then fail "score.json holds a subject ID"; fi
mv "$O/score.json.part" "$O/score.json" || fail "cannot move score.json into place"
echo "$(date '+%F %T') stage 244 DONE"
exit 0
