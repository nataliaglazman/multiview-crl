#!/bin/bash
# Stage 242's scorer inside one CPU-only Run:ai job (rules in causal/stage242/NOTES.md, with correction 1): stage 150's
# fifteen 2 mm codes, and the 3 mm codes of stages 90, 109, 113, 114 and 127 (described; any missing is skipped with a
# note), read by score242.py on stage 107's route: TwoNN, Levina-Bickel and the noise ratio on all, held-out and
# training subjects. Nothing per subject is written: score.json holds per-code numbers only and is checked for a
# subject ID before the job ends; it and the log are the only files meant to leave the cluster. The job always exits 0;
# its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage242/job_s242.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage242
fail() { echo "$(date '+%F %T') stage 242 FAILED: $1"; exit 0; }
export PYTHONPATH=$D/stage242:$D/stage107:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "$(date '+%F %T') stage 242 score on $(hostname); $(nproc) CPUs visible"
mkdir -p "$O" || fail "cannot make adni/stage242"
[ -e "$O/score.json" ] && fail "adni/stage242/score.json already exists"
for f in bank_n4_64/manifest.csv stage105/anchors.csv; do [ -s "$A/$f" ] || fail "missing $f"; done
codes=()
for U in 32 64 128 512 1024; do
    for S in 42 1 2; do
        p=$A/stage150/c$U/exports/adni_n4_96_codebatch_predict1_c${U}_20k_j3_s$S.npz
        [ -s "$p" ] || fail "missing stage 150 export c$U s$S"
        codes+=("2mm_c${U}_s$S=$p")
    done
done
three() {
    local U=$1 dir=$2 S p
    for S in 42 1 2; do
        p=$A/$dir/adni_codebatch_predict1_c${U}_20k_s$S.npz
        if [ -s "$p" ]; then codes+=("3mm_c${U}_s$S=$p"); else echo "3 mm c$U s$S not found under $dir; not read"; fi
    done
}
three 16 stage90/c2/exports
three 32 stage90/c3/exports
three 64 stage109/c64/exports
three 128 stage113/c128/exports
three 256 stage114/c256/exports
three 512 stage127/c512/exports
echo "$(date '+%F %T') ${#codes[@]} codes to read"
python -c "import score242, adni_purepy
assert '/stage242/' in score242.__file__ and '/stage107/' in adni_purepy.__file__, (score242.__file__, adni_purepy.__file__)
print('modules as expected')" || fail "modules"
python "$D/stage242/score242.py" score "$O/score.json.part" --manifest "$A/bank_n4_64/manifest.csv" \
    --anchors "$A/stage105/anchors.csv" --codes "${codes[@]}" --jobs 8 || fail "the scorer exited with status $?"
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/score.json.part"; then fail "score.json holds a subject ID"; fi
mv "$O/score.json.part" "$O/score.json" || fail "cannot move score.json into place"
echo "$(date '+%F %T') stage 242 DONE"
exit 0
