#!/bin/bash
# Stage 210 on CREATE (rules in causal/stage210/NOTES.md): watches from the PC every 10 minutes, for up to 10 days, until
# each seed is exported or failed. A failed ssh to CREATE (its MFA lapses from time to time) is logged and the watch
# goes on. Each export (per-subject codes) is streamed to Run:ai's adni/stage210/exports/ through the PC (nothing
# written on the PC) and its sha256 compared on both sides; the run's log and the GPU samples come to the PC after the
# subject-ID check. Stage 157's wait_s157c.sh (seeds) with the names changed.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage210
ROOT=${ROOT:-/scratch/users/k24058220/stage157/root}
C=$ROOT/$D
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
SHARE="-o BatchMode=yes -o LogLevel=ERROR -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-s157-%r@%h:%p -o ControlPersist=24h"
cr() { ssh $SHARE create "$@"; }
share() { ssh $SHARE -O check create 2> /dev/null || ssh $SHARE -fN create; }
share || true
ra() { ssh -o BatchMode=yes aicheadnode "$@"; }
mkdir -p "$S/out/logs"
fetch() { # CREATE-PATH PC-DIR
    local n
    n=$(cr "if [ -f $1 ]; then grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $1; else echo missing; fi" < /dev/null)
    if [ "$n" = 0 ]; then scp -q $SHARE "create:$1" "$2" && echo "copied ${1#$C/}";
    else echo "not copied (${n} lines shaped like a subject ID, or missing): ${1#$C/}"; fi
}
declare -A done_
for _ in $(seq 1 1440); do
    share || true
    if ! cr true < /dev/null; then echo "$(date '+%F %H:%M') CREATE's ssh fails (authenticate at the ARC portal)"; sleep 600; continue; fi
    for seed in 42 1 2; do
        [ -n "${done_[$seed]:-}" ] && continue
        name=adni_n4_192_codebatch_predict1_c64_20k_j6_s$seed
        if cr "test -f $C/adni/stage210/EXPORTED_s$seed" < /dev/null; then
            src=$C/adni/stage210/exports/$name.npz
            dest=$R/adni/stage210/exports/$name.npz
            ra "mkdir -p $R/adni/stage210/exports" < /dev/null
            cr "cat $src" < /dev/null | ra "cat > $dest.part && mv $dest.part $dest"
            here=$(cr "sha256sum $src" < /dev/null | cut -c1-64)
            there=$(ra "sha256sum $dest" < /dev/null | cut -c1-64)
            if [ -n "$here" ] && [ "$here" = "$there" ]; then
                echo "$(date '+%F %H:%M') seed $seed exported; the export is on Run:ai (${here:0:12})"
                fetch "$C/adni/stage210/logs/run_s$seed.log" "$S/out/logs/"
                fetch "$C/adni/stage210/logs/gpu_s$seed.csv" "$S/out/logs/"
                done_[$seed]=exported
            else
                echo "$(date '+%F %H:%M') seed $seed: the export's sha256 differs on Run:ai; trying again next poll"
            fi
        elif cr "test -f $C/adni/stage210/FAILED_s$seed && ! squeue -u k24058220 -h -o %j | grep -q '^s210-s$seed\$'" < /dev/null; then
            echo "$(date '+%F %H:%M') seed $seed failed and no link is left: $(cr "tail -2 $C/adni/logs/$name.log" < /dev/null | grep -vE '[0-9]{3}_S_[0-9]{3,5}')"
            done_[$seed]=failed
        else
            step=$(cr "grep -E '^step +[0-9]+ ' $C/adni/logs/$name.log 2> /dev/null | grep -v rebuilt | tail -1 | cut -c1-60" < /dev/null)
            state=$(cr "squeue -u k24058220 -h -o '%j %T' | grep '^s210-s$seed ' | awk '{print \$2}' | sort | uniq -c | tr '\n' ' '" < /dev/null)
            echo "$(date '+%F %H:%M') seed $seed: ${step:-not started} | queue: ${state:-none}"
        fi
    done
    n=0; for s in 42 1 2; do [ -n "${done_[$s]:-}" ] && n=$((n + 1)); done
    [ "$n" = 3 ] && break
    sleep 600
done
echo "seeds: $(for s in 42 1 2; do printf '%s %s; ' "$s" "${done_[$s]:-unfinished}"; done)"
