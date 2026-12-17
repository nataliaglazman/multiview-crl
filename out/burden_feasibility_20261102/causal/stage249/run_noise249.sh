#!/bin/bash
# Stage 249's simulation on the PC (rules in NOTES.md); simulated data only, no ADNI data, no cluster job.
#   bash run_noise249.sh calib      # calibration steps 1-2 and the confirmation (never builds J) -> sim/calibration.json
#   bash run_noise249.sh margin     # only after the calibration's numbers are in NOTES.md: N0R 200 full draws, N1R 100
#   bash run_noise249.sh rules      # m_J', the checks, rule J' on stage 240's held-out Delta_J
#   bash run_noise249.sh described  # curves alone at the chosen gamma (codes), then 20 full draws per near-miss setting
# Workers: WORKERS (default 8), one thread each; every phase resumes from the draws already written.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage249
export PYTHONPATH=$S:$D/causal/stage240:$D/causal/stage187:$D/causal/stage219:$D:out/regional_pilot_20261028/shim:.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
W=${WORKERS:-8}
RUN="taskset -c 0-15 $PY $S/noise249.py"
CAL=$S/sim/calibration.json
mkdir -p "$S/sim"
echo "$(date '+%F %T') stage 249 $1, $W workers"
case "$1" in
  calib)
    $RUN calibrate "$S/sim" --workers "$W" ;;
  margin)
    grep -q "^- \*\*Calibration result" "$S/NOTES.md" || { echo "the calibration's numbers are not in NOTES.md"; exit 1; }
    $RUN draw "$S/sim/n0r.json" --scenario N0R --mode full --calibration "$CAL" --draws 200 --start 0 --workers "$W"
    $RUN draw "$S/sim/n1r.json" --scenario N1R --mode full --calibration "$CAL" --draws 100 --start 0 --workers "$W" ;;
  rules)
    $RUN rules "$S/sim/rules.json" --calibration "$CAL" --null "$S/sim/n0r.json" --power "$S/sim/n1r.json" \
        > "$S/sim/rules.log" ;;
  described)
    $RUN draw "$S/sim/curves_alone.json" --scenario N0R --mode codes --calibration "$CAL" --set fp=0 noise=0 \
        --draws 4 --start 508 --workers "$W"
    # no pair passed: the near-miss settings in place of the other passing pairs (NOTES.md, before any margin result)
    for key in g0.5_fp0.18_n0.05_k1 g1_fp0.18_n0.05_k1; do
      $RUN draw "$S/sim/near_$key.json" --scenario N0R --mode full --calibration "$CAL" --pair "$key" --draws 20 \
          --start 0 --workers "$W"
    done
    $RUN draw "$S/sim/near_g0.75_fp0.135_n0.025_k1.json" --scenario N0R --mode full \
        --set gamma=0.75 fp=0.135 noise=0.025 kappa=1 --draws 20 --start 0 --workers "$W"
    $RUN near "$S/sim/near.json" "$S/sim/n0r.json" "$S/sim/near_g0.5_fp0.18_n0.05_k1.json" \
        "$S/sim/near_g1_fp0.18_n0.05_k1.json" "$S/sim/near_g0.75_fp0.135_n0.025_k1.json" > "$S/sim/near.log" ;;
  *) echo "phase: calib | margin | rules | described"; exit 2 ;;
esac
echo "$(date '+%F %T') stage 249 $1 DONE"
