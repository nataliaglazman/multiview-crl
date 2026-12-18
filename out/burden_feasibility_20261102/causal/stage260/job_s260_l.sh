#!/bin/bash
# Stage 260 part L, the layers (rules and amendments A1, A2 in causal/stage260/NOTES.md, written 18 Dec before any part L
# or W result): one V100 job, layers260.py for c512 (stage 150's runs, loaded with the root's warm.py as stage 150
# exported them) and E512 (stage 251's runs, stage 228's warm.py and export228.py), seeds 42, 1, 2, gate E against each
# export. Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage260/job_s260_l.sh
# Writes adni/stage260/layers/: per-subject codes (they stay on the cluster) and {C,E}_s{seed}.json (aggregates). A
# kind and seed whose JSON exists is done and skipped; one with only some outputs (a pod moved mid-run) has them moved
# to adni/stage260/preempted/ and runs again. Refuses if a JSON or log holds a subject ID.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage260
L=$O/layers
SHIM=out/regional_pilot_20261028/shim
PC=$D/stage260:$D/stage90:$D:$SHIM:.
PE=$D/stage260:$D/stage228:$D/stage90:$D:$SHIM:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTHONWARNINGS=ignore
mkdir -p "$O/logs" "$L"
echo "$(date '+%F %T') stage 260 part L layers on $(hostname)"
echo "gpu $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)"
PYTHONPATH=$PC python -c "import layers260, warm, code_audit
assert layers260.__file__.endswith('/stage260/layers260.py'), layers260.__file__
assert warm.__file__.endswith('/burden_feasibility_20261102/warm.py') and code_audit.warm is warm, warm.__file__
print('C: layers260.py from stage260, the root warm.py')"
PYTHONPATH=$PE python -c "import layers260, warm, export228
assert warm.__file__.endswith('/stage228/warm.py'), warm.__file__
assert export228.__file__.endswith('/stage228/export228.py'), export228.__file__
print('E: layers260.py from stage260, stage 228 warm.py and export228.py')"
declare -A NAMES=([C]="Cmap100 Cpool100 Chidden100 Ccode100 Cfull" [E]="Emap100 Ecode100 Efull")
for s in 42 1 2; do
    for kind in C E; do
        if [ -f "$L/${kind}_s$s.json" ]; then echo "$kind seed $s: already done"; continue; fi
        partial=""
        for n in ${NAMES[$kind]}; do [ -e "$L/${n}_s$s.npz" ] && partial="$partial $L/${n}_s$s.npz"; done
        if [ -n "$partial" ]; then
            P=$O/preempted/$(date +%m%d_%H%M%S)_${kind}_s$s
            mkdir -p "$P" && mv $partial "$P/"
            echo "$(date '+%F %T') $kind seed $s had partial outputs (a moved pod): moved to $P"
        fi
        case "$kind" in
            C) RUN=adni_n4_96_codebatch_predict1_c512_20k_j3_s$s; EXPORT=$A/stage150/c512/exports/$RUN.npz; P_=$PC ;;
            E) RUN=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s$s; EXPORT=$A/stage251/exports/$RUN.npz; P_=$PE ;;
        esac
        PYTHONPATH=$P_ python "$D/stage260/layers260.py" "$kind" "$A/runs/$RUN" "$EXPORT" "$L" "$s" \
            > "$O/logs/layers_${kind}_s$s.log" 2>&1
        grep -E '^(GATE E|LAYERS DONE)' "$O/logs/layers_${kind}_s$s.log" | cut -c1-160 || true
    done
done
for f in "$L"/*.json "$O"/logs/layers_*.log; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
n=$(ls "$L"/C_s*.json "$L"/E_s*.json 2> /dev/null | wc -l)
[ "$n" -eq 6 ] || { echo "stage 260 part L layers did not finish ($n of 6)"; exit 1; }
echo "$(date '+%F %T') stage 260 part L layers DONE"
