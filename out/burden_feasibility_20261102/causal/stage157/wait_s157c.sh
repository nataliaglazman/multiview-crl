#!/bin/bash
# Stage 157 step 3 on CREATE (rules in HANDOFF section 6): watches from the PC every 10 minutes. A failed ssh to
# CREATE (its MFA lapses from time to time) is logged and the watch goes on.
#   wait_s157c.sh smoke   until the smoke log ends (DONE, a failure or a traceback; up to 12 hours), then copies
#                         smoke.json and the smoke's logs to the PC, each first checked on CREATE for anything shaped
#                         like an ADNI subject ID, and prints the 90% rule.
#   wait_s157c.sh seeds   until each seed is exported or failed (up to 10 days). Each export (per-subject codes) is
#                         streamed to Run:ai's adni/stage157/exports/ through the PC (nothing written on the PC) and
#                         its sha256 compared; the run's log comes to the PC after the ID check.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage157
ROOT=${ROOT:-/scratch/users/k24058220/stage157/root}
C=$ROOT/$D
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
WHAT=$1
SHARE="-o BatchMode=yes -o LogLevel=ERROR -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-s157-%r@%h:%p -o ControlPersist=24h"  # one shared, authenticated connection: CREATE resets quick repeated logins
cr() { ssh $SHARE create "$@"; }
share() { ssh $SHARE -O check create 2> /dev/null || ssh $SHARE -fN create; }  # the master, detached, before any $(...)
share || true
ra() { ssh -o BatchMode=yes aicheadnode "$@"; }
mkdir -p "$S/out/logs"
fetch() { # CREATE-PATH PC-DIR
    local n
    n=$(cr "if [ -f $1 ]; then grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $1; else echo missing; fi")  # grep -c exits 1 on 0
    if [ "$n" = 0 ]; then scp -q $SHARE "create:$1" "$2" && echo "copied ${1#$C/}";
    else echo "not copied (${n} lines shaped like a subject ID, or missing): ${1#$C/}"; fi
}
if [ "$WHAT" = smoke ]; then
    for _ in $(seq 1 72); do
        share || true
        if ! cr true; then echo "$(date '+%H:%M') CREATE's ssh fails (authenticate at the ARC portal)"; sleep 600; continue; fi
        last=$(cr "grep -vE '[0-9]{3}_S_[0-9]{3,5}' $C/adni/logs/stage157c_smoke.log 2> /dev/null | tail -1")
        echo "$(date '+%H:%M') ${last:0:120}"
        cr "grep -qE 'smoke DONE|failed|holds a subject ID|Traceback' $C/adni/logs/stage157c_smoke.log 2> /dev/null" && break
        sleep 600
    done
    fetch "$C/adni/stage157/smoke.json" "$S/out/"
    for f in smoke_run.log smoke_export.log smoke_gpu.csv; do fetch "$C/adni/stage157/logs/$f" "$S/out/logs/"; done
    fetch "$C/adni/logs/stage157c_smoke.log" "$S/out/logs/"
    if [ -s "$S/out/smoke.json" ]; then
        "${PY:-$HOME/miniconda3/envs/monai_env/bin/python}" -c "import json, sys
s = json.load(open(sys.argv[1]))
print('smoke:', s['rule'], f\"(peak {s['peak_gib']} of {s['card_gib']} GiB, {s['card']}; {s['peak_source']})\")
print(json.dumps(s['described'], indent=1))" "$S/out/smoke.json"
    fi
    exit 0
fi
[ "$WHAT" = seeds ] || { echo "smoke or seeds"; exit 1; }
declare -A done_
for _ in $(seq 1 1440); do
    share || true
    if ! cr true; then echo "$(date '+%F %H:%M') CREATE's ssh fails (authenticate at the ARC portal)"; sleep 600; continue; fi
    for seed in 42 1 2; do
        [ -n "${done_[$seed]:-}" ] && continue
        name=adni_n4_192_codebatch_predict1_c20_20k_j6_s$seed
        if cr "test -f $C/adni/stage157/EXPORTED_s$seed"; then
            src=$C/adni/stage157/exports/$name.npz
            dest=$R/adni/stage157/exports/$name.npz
            ra "mkdir -p $R/adni/stage157/exports"
            cr "cat $src" | ra "cat > $dest.part && mv $dest.part $dest"
            here=$(cr "sha256sum $src" | cut -c1-64)
            there=$(ra "sha256sum $dest" | cut -c1-64)
            if [ -n "$here" ] && [ "$here" = "$there" ]; then
                echo "$(date '+%F %H:%M') seed $seed exported; the export is on Run:ai (${here:0:12})"
                fetch "$C/adni/stage157/logs/run_s$seed.log" "$S/out/logs/"
                done_[$seed]=exported
            else
                echo "$(date '+%F %H:%M') seed $seed: the export's sha256 differs on Run:ai; trying again next poll"
            fi
        elif cr "test -f $C/adni/stage157/FAILED_s$seed && ! squeue -u k24058220 -h -o %j | grep -q '^s157-s$seed\$'"; then
            echo "$(date '+%F %H:%M') seed $seed failed and no link is left: $(cr "tail -2 $C/adni/logs/$name.log" | grep -vE '[0-9]{3}_S_[0-9]{3,5}')"
            done_[$seed]=failed
        else
            step=$(cr "grep -E '^step +[0-9]+ ' $C/adni/logs/$name.log 2> /dev/null | tail -1 | cut -c1-11")
            echo "$(date '+%F %H:%M') seed $seed: ${step:-not started}"
        fi
    done
    n=0; for s in 42 1 2; do [ -n "${done_[$s]:-}" ] && n=$((n + 1)); done  # ${#done_[@]} is unbound while empty under set -u
    [ "$n" = 3 ] && break
    sleep 600
done
echo "seeds: $(for s in 42 1 2; do printf '%s %s; ' "$s" "${done_[$s]:-unfinished}"; done)"
