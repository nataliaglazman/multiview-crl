#!/bin/bash
# Stage 193's exports (rules in causal/stage193/NOTES.md, written 12 Dec about 22:08, before any of its results): every
# saved checkpoint of one of stage 189's runs (model_02000.pt ... model_20000.pt), each exported as stage 189 exported
# its model.pt. Each checkpoint gets a folder in adni/stage193/ckpt/ holding links to its run's report.json and to the
# checkpoint as model.pt. Run inside Run:ai on an A100:
#   bash out/burden_feasibility_20261102/stage193/job_s193_export.sh RUN
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage193
RUN=${1:?usage: job_s193_export.sh RUN}
case "$RUN" in
    adni_n4_96_uniform_predict1_c20_20k_j3_s42|adni_n4_96_uniform_predict1_c20_20k_j3_s1) ;;
    adni_n4_96_uniform_predict1_c20_20k_j3_s2|adni_n4_96_codebatch_predict1_c20_20k_j3_r189_s42) ;;
    *) echo "unsupported run: $RUN"; exit 2 ;;
esac
export PYTHONPATH=$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8
mkdir -p "$O/ckpt" "$O/exports" "$O/logs"
echo "$(date '+%F %T') stage 193 exports of $RUN on $(hostname); adni_width.py $(sha256sum $D/stage90/adni_width.py | cut -c1-12)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
src=$(realpath "$A/runs/$RUN")
test -f "$src/report.json" || { echo "missing $src/report.json"; exit 1; }
dirs=()
for step in 02000 04000 06000 08000 10000 12000 14000 16000 18000 20000; do
    test -f "$src/model_$step.pt" || { echo "missing checkpoint: $src/model_$step.pt"; exit 1; }
    c=$O/ckpt/${RUN}_step$step
    if [ -e "$c" ] || [ -e "$O/exports/${RUN}_step$step.npz" ]; then echo "$c already exists; refusing to overwrite"; exit 1; fi
    mkdir -p "$c"
    ln -s "$src/report.json" "$c/report.json"
    ln -s "$src/model_$step.pt" "$c/model.pt"
    dirs+=("$c")
done
python "$D/stage90/adni_width.py" export "$O/exports" "${dirs[@]}" > "$O/logs/export_$RUN.log" 2>&1
for c in "${dirs[@]}"; do
    test -f "$O/exports/$(basename "$c").npz" || { echo "missing export: $(basename "$c")"; exit 1; }
done
echo "$(grep -c '^EXPORT' "$O/logs/export_$RUN.log") exports"
echo DONE > "$O/DONE_$RUN"
echo "$(date '+%F %T') stage 193 exports of $RUN DONE"
