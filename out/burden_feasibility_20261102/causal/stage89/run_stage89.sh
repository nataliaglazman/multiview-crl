#!/bin/bash
# Stage 89 (rules in HANDOFF section 6, written 27 Nov before this script and any result): label-free width checks.
#   fetch   stage 79's 27 runs and stage 74's 4- to 10-unit runs, read-only from the cluster, into runs79/ and runs74/
#   a       A: stage 74's 12- and 16-unit codes charted at 6-9 units (chart_check.py --certificate)
#   export  pool exports: stage 79's into causal/pool/ (no name exists on the PC), stage 74's into pool74/ (8-10 collide)
#   c       C: stage 79's 12-, 14- and 16-unit codes charted at 9-11 units (--certificate --save)
#   sweep   C: stage 79 scored as run_pc.sh 79 would (width_sweep measure and score, width_rules)
#   d       D and B: width_checks.py (cross-width completeness, threshold bands, lesion centre)
#   style   C: the style audit over stage 79's runs (heavy; last)
# No training and no Run:ai jobs. THREADS (default 3) caps every process; two charts run side by side on the GPU.
#   bash out/burden_feasibility_20261102/causal/stage89/run_stage89.sh PHASE...
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage89
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
T=${THREADS:-3}
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T
REMOTE=/nfs/home/nglazman/crl-2/multiview-crl/$D
F=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1  # stage 74, fixed bank
R=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_abl_codebatch_predict1           # stage 79, drawn bank
sfx() { [ "$1" = 42 ] && echo "" || echo "_s$1"; }
SEEDS="42 3 4"
W79="4 6 8 9 10 11 12 14 16"
W74="4 5 6 7 8 9 10"
mkdir -p "$S/runs74" "$S/runs79" "$S/pool74" "$S/logs" "$S/charts"

fetch() {  # PREFIX FOLDER WIDTH...
    local prefix=$1 folder=$2 n; shift 2
    for w in "$@"; do
        for seed in $SEEDS; do
            n=${prefix}_c${w}_20k$(sfx "$seed")
            [ -f "$S/$folder/$n/model.pt" ] && continue
            ssh -o BatchMode=yes aicheadnode "grep -qx DONE $REMOTE/logs/$n.log" || { echo "$n has not finished"; exit 1; }
            scp -rq -o BatchMode=yes "aicheadnode:$REMOTE/runs/$n" "$S/$folder/"
            scp -q -o BatchMode=yes "aicheadnode:$REMOTE/logs/$n.log" "$S/logs/"
            grep -qx DONE "$S/logs/$n.log" || { echo "$n: copied log does not end in DONE"; exit 1; }
        done
    done
}

chart() {  # OUT UNITS LABEL=RUN...
    local out=$1 u=$2; shift 2
    "$PY" "$D/chart_check.py" "$out.json" --units "$u" --certificate "${EXTRA[@]}" --runs "$@" > "$out.txt" 2>&1
}

for phase in "$@"; do
    echo "$(date +%H:%M) phase $phase"
    case $phase in
    fetch)
        for w in $W79; do  # no stage 79 name may exist on the PC (checked 27 Nov; checked again here)
            for seed in $SEEDS; do
                n=${R}_c${w}_20k$(sfx "$seed")
                for f in "$D/runs/$n" "$D/causal/pool/$n.npz" "$D/causal/$n.npz" "$D/causal/codes/$n.npz"; do
                    if [ -e "$f" ] && [ ! -f "$S/runs79/$n/model.pt" ]; then echo "name collision: $f"; exit 1; fi
                done
            done
        done
        fetch "$R" runs79 $W79
        fetch "$F" runs74 $W74
        ;;
    a)
        EXTRA=()
        for pair in "6 7" "8 9"; do
            for u in $pair; do
                runs=()
                for w in 12 16; do
                    for seed in $SEEDS; do
                        runs+=("a${w}_u${u}_s$seed=$D/causal/stage82/wide_runs/${F}_c${w}_20k$(sfx "$seed")")
                    done
                done
                chart "$S/chart_a_u$u" "$u" "${runs[@]}" &
            done
            wait
        done
        ;;
    export)
        RUNS79=() RUNS74=()
        for w in $W79; do for seed in $SEEDS; do RUNS79+=("$S/runs79/${R}_c${w}_20k$(sfx "$seed")"); done; done
        for w in $W74; do for seed in $SEEDS; do RUNS74+=("$S/runs74/${F}_c${w}_20k$(sfx "$seed")"); done; done
        "$PY" -c "import sys; from pathlib import Path; import pool_check
pool_check.export(sys.argv[1:28])
pool_check.export(sys.argv[28:], out_dir=Path('$S/pool74'))" "${RUNS79[@]}" "${RUNS74[@]}" > "$S/export.log" 2>&1
        ;;
    c)
        EXTRA=(--save)
        for pair in "9 10" "11"; do
            for u in $pair; do
                runs=()
                for w in 12 14 16; do
                    for seed in $SEEDS; do runs+=("c${w}_u${u}_s$seed=$S/runs79/${R}_c${w}_20k$(sfx "$seed")"); done
                done
                chart "$S/chart_c_u$u" "$u" "${runs[@]}" &
            done
            wait
        done
        mv "$D"/causal/stage82/charts/c1[246]_u*_s*_u*.npz "$S/charts/"  # --save writes into stage 82's folder
        ;;
    sweep)
        PAIRS=() CODES=()
        for seed in $SEEDS; do
            for w in $W79; do
                n=${R}_c${w}_20k$(sfx "$seed")
                PAIRS+=("c${w}_s$seed=$S/runs79/$n")
                CODES+=("$D/causal/codes/$n.npz")
            done
        done
        "$PY" "$D/width_sweep.py" measure "$S/width_sweep.json" "$D/causal/codes" "${PAIRS[@]}" > "$S/width_measure.log" 2>&1
        "$PY" "$D/width_sweep.py" score "$S/width_sweep.json" --latents 10 --figure "$S/width_sweep.png" \
            > "$S/width_sweep.txt" 2>&1
        "$PY" "$D/width_rules.py" "$S/width_rules.json" "${CODES[@]}" --latents 10 --bank "$D/bank_causal_nofield" \
            --borrowed-offset 0.63 > "$S/width_rules.log" 2>&1
        ;;
    d)
        "$PY" "$D/width_checks.py" "$S/width_checks.json" > "$S/width_checks.txt" 2> "$S/width_checks.log"
        ;;
    style)
        RUNS=()
        for seed in $SEEDS; do for w in $W79; do RUNS+=("$S/runs79/${R}_c${w}_20k$(sfx "$seed")"); done; done
        "$PY" "$D/style_audit.py" "$S/style_audit.json" "${RUNS[@]}" > "$S/style_audit.txt" 2>&1
        ;;
    *) echo "unknown phase $phase"; exit 1 ;;
    esac
done
echo "$(date +%H:%M) done: $*"
