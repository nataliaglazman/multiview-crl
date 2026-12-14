#!/bin/bash
# Stage 203 inside one CPU-only Run:ai job (rules in causal/stage203/NOTES.md): stage 197b's stretch maps read through
# several grids together (GEO8 + GEO16 + GEO64; three 64-box grids) and through GEO64 alone at the same widths, then the
# rules. Nothing per subject is written. Only score.json and rules.txt are meant to leave the cluster; each is checked
# for a subject ID first. The job always exits 0, so Run:ai never reruns it (stages 197 and 198's crash loop); its last
# line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage203/job_s203.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage203
fail() { echo "$(date '+%F %T') stage 203 FAILED: $1"; exit 0; }
mkdir -p "$O" || fail "cannot make $O"
export PYTHONPATH=$D/stage203:$D/stage197:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "$(date '+%F %T') stage 203 on $(hostname); CPUs allowed $(grep Cpus_allowed_list /proc/self/status | cut -f2)"
[ -e "$O/score.json" ] && fail "adni/stage203/score.json already exists"
python -c "import region_adni as R, crop_gate, score179, score197, score203
assert R.__file__.endswith('/stage156/region_adni.py'), R.__file__
assert crop_gate.__file__.endswith('/stage156/crop_gate.py'), crop_gate.__file__
assert score179.__file__.endswith('/stage179/score179.py') and score197.__file__.endswith('/stage197/score197.py')
assert score203.__file__.endswith('/stage203/score203.py'), score203.__file__
print('modules: stage156 for region_adni and crop_gate; stage179, stage197 and stage203 as expected')" || fail "modules"
python "$D/stage203/score203.py" "$O/score.json" --work "$A/stage156/work" --bank "$A/bank_n4_96" \
    --maps "$A/stage197b/maps" --cached200 "$A/stage200/score.json" \
    --exports156 "$A/stage131/exports" --ae96 "$A/stage144/ae96/trained.npz" \
    --ae96-untrained "$A/stage144/ae96/untrained.npz" --floors "$A/stage156/floors" --stage150 "$A/stage150" \
    --manifest "$A/bank_n4_96/manifest.csv" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --jobs 30
status=$?
[ -s "$O/score.json" ] || fail "score203.py exited with status $status and wrote no score.json"
python "$D/stage203/score203.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null || fail "rules"
for f in "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
done
grep -q '"stopped"' "$O/score.json" && echo "$(date '+%F %T') stage 203 stops on a check (see rules.txt)"
echo "$(date '+%F %T') stage 203 DONE"
exit 0
