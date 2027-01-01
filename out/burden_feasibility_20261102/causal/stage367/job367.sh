#!/bin/bash
# Stage 367 (rules: causal/stage367/NOTES.md): the free checks, one CPU job, nothing trained. Per-person files stay in adni/stage367/parts; report.json and the logs hold group results.
# Always exits 0 (a non-zero exit makes Run:ai start the pod again). A step that stops is tried again after ten minutes, at most twelve times, so a script can be mended without a second job;
# finished pieces are kept.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage367; O=$A/stage367; L=$O/logs; mkdir -p "$L" "$O/parts"
say() { echo "$(date '+%F %T') $*"; }
for pair in stage317/plain317.py:86b931499eba stage305/score305.py:2eef42049537 stage281/core281.py:f670bf5e227f stage260/score260.py:1b4d75bfdf3e stage187/own_parts.py:11daf0021267 \
    stage187/adni_anchors.py:da8b2c4ebbc8 stage187/shared_measures.py:bc51d9a6b49d stage187/code_to_code.py:161ddf192cb7 stage330/window330.py:4ae52d88c660; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || { say "JOB FAILED: ${pair%%:*} is not ${pair##*:}"; exit 0; }
done
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
export PYTHONPATH=$H:$D/stage330:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage90:$D:out/regional_pilot_20261028/shim:.
threads() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1; }
tables=(--anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv")
say "stage 367 on $(hostname), rules $(sha256sum "$H/rules367.md" | cut -c1-12), one367.py $(sha256sum "$H/one367.py" | cut -c1-12)"
step() {
    for try in $(seq 12); do
        python -c 'import one367; one367.main()' "$1" "$A" "$O" "${tables[@]}" --jobs "${S367_JOBS:-8}" --threads "${S367_THREADS:-16}" >> "$L/$1.log" 2>&1 && return 0
        say "$1 stopped (try $try): $(tail -n 1 "$L/$1.log" | cut -c1-200)"; sleep "${S367_WAIT:-600}"
    done
    return 1
}
threads 2; step reads || { say "JOB FAILED: reads"; exit 0; }; say "reads done"
threads "${S367_THREADS:-16}"; step maps || { say "JOB FAILED: maps"; exit 0; }; say "maps done"
threads 2; step repeats || { say "JOB FAILED: repeats"; exit 0; }; say "repeats done"
threads "${S367_THREADS:-16}"; step report || { say "JOB FAILED: report"; exit 0; }
python "$H/recount367.py" "$O/parts" "$O/report.json" > "$L/recount.log" 2>&1; tail -n 1 "$L/recount.log" | cut -c1-200
if grep -qaE '[0-9]{3}_S_[0-9]{3,5}' "$O/report.json" "$L"/*.log; then say "JOB FAILED: an output holds a subject ID"; exit 0; fi
say "JOB DONE"
