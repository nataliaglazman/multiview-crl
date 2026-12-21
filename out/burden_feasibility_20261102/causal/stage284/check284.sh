#!/bin/bash
# Stage 284's gate C (rules in causal/stage284/NOTES.md, written before the runs): the checksums of the trainer, the
# bundler, the measure and stage 277's reading code this stage imports, and train284.sh's dry run against train277.sh's
# E8 dry run with the seed and the run name masked. Before the start it also checks that none of the ten runs exists.
#   bash out/burden_feasibility_20261102/causal/stage284/check284.sh
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage284
ok=1
check() {
    local got
    got=$(sha256sum "$1" | cut -c1-12)
    if [ "$got" = "$2" ]; then echo "ok    $1 is $got"; else echo "FAIL  $1 is $got, not $2"; ok=0; fi
}
check $D/causal/stage267/warm.py cee2a4d38d02
check $D/causal/stage277/bundle277.py 5d61926d4a48
check $D/causal/stage96/nonlinear_complete.py 741910a29996
check $D/causal/stage277/summary277.py ebec44cd05b6
check $D/causal/stage277/describe277.py 818a8b6fc3bc
echo "info  gate G2's reference $D/causal/stage277/a8.json is $(sha256sum $D/causal/stage277/a8.json | cut -c1-12)"
mask() { sed -E 's/_c8_20k_s[0-9]+/_c8_20k_sN/g; s/--seed [0-9]+$/--seed N/'; }
old_all=$(DRY=1 bash $D/causal/stage277/train277.sh e8)
new_all=$(DRY=1 bash $S/train284.sh)
old=$(mask <<< "$old_all" | sort -u)
new=$(mask <<< "$new_all" | sort -u)
seeds=$(grep -oE -- '--seed [0-9]+$' <<< "$new_all" | cut -d' ' -f2 | tr '\n' ' ')
if [ "$(wc -l <<< "$old")" = 1 ] && [ "$old" = "$new" ]; then
    echo "ok    train284.sh's ten commands are train277.sh's E8 command with only the seed and the name changed"
else
    echo "FAIL  the dry runs differ:"; diff <(echo "$old") <(echo "$new"); ok=0
fi
if [ "$seeds" = "16 17 18 19 20 21 22 23 24 25 " ]; then echo "ok    seeds $seeds"; else echo "FAIL  seeds $seeds"; ok=0; fi
P=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_codebatch_predict0
existing=$(for s in 16 17 18 19 20 21 22 23 24 25; do
    for f in "$D/runs/${P}_c8_20k_s$s" "$D/logs/${P}_c8_20k_s$s.log" "$D/causal/${P}_c8_20k_s$s.npz"; do
        [ -e "$f" ] && echo "$f"
    done
done)
if [ -z "$existing" ]; then echo "ok    none of the ten runs, logs or bundles exists yet"; else echo "note  already present: $existing"; fi
echo "the trainer's command:"; head -1 <<< "$new_all"
if [ "$ok" = 1 ]; then echo "GATE C PASSES"; else echo "GATE C FAILS"; exit 1; fi
