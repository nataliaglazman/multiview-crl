#!/bin/bash
# Stage 259: hands seeds over from the Run:ai jobs to the CREATE job that waits at its gate (create_job.sbatch).
#   bash causal/stage259/create/handover.sh "SEEDS" TAG...     e.g.  handover.sh "11 12 13 14 15" b
# 1. The CREATE job must be at its gate (stage259/started_c is there).
# 2. Suspends the Run:ai jobs burden-s259-TAG and waits until they no longer run. Suspended, not deleted:
#    `runai training standard resume NAME --project nglazman` brings one back, and it would go on from its finished
#    blocks. The blocks they were in the middle of are lost, as at every eviction.
# 3. Copies every finished block of those seeds (model.pt, carry.pt, report.json and the log) and the two job logs to
#    CREATE through this PC, and compares sha256 on both sides.
# 4. Writes stage259/go_c with the seeds, and the CREATE job starts their chains.
# If a step fails, no go is written, and the CREATE job ends at its gate without training.
set -uo pipefail
SEEDS=$1
shift
CM=/run/user/$(id -u)/cm-create
R=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102
T=/scratch/users/k24058220/crl-2/multiview-crl/out/burden_feasibility_20261102
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_n20k_abl_codebatch_predict1_c8_20k_a100
src() { ssh -o BatchMode=yes -o ConnectTimeout=30 aicheadnode "$1"; }
dst() { ssh -o BatchMode=yes -o ConnectTimeout=30 -o ControlPath="$CM" create "$1" 2> /dev/null; }
say() { echo "$(date '+%F %T') $*"; }
[ -n "$(dst "cat $T/stage259/started_c")" ] || { say "STOP: the CREATE job is not at its gate"; exit 1; }
for tag in "$@"; do
    say "suspending burden-s259-$tag on Run:ai"
    src "runai training standard suspend burden-s259-$tag --project nglazman" 2>&1 | tail -2
done
for tag in "$@"; do
    stopped="" last="-"
    for _ in $(seq 1 36); do
        status=$(src "runai training standard list --project nglazman --page-size 200 2>&1 | awk '\$1 == \"burden-s259-$tag\" {print \$4, \$7}'")
        [ "$status" = "$last" ] || say "burden-s259-$tag: ${status:-not listed}"
        last=$status
        case "$status" in
            Running* | "") ;;
            *" 0/"* | Suspended* | Stopped*) stopped=1 && break ;;
        esac
        sleep 10
    done
    [ -n "$stopped" ] || { say "STOP: burden-s259-$tag is still running, or its state is unknown ($status)"; exit 1; }
done
sleep 20 # a stopped pod's processes can write for a few seconds more
pattern=$(for s in $SEEDS; do printf '%s ' "${P}_to*k_s$s.log"; done)
names=$(src "cd $R/logs && grep -lax DONE $pattern 2> /dev/null | sed 's/\.log\$//' | LC_ALL=C sort")
[ -n "$names" ] || { say "STOP: no finished block found on Run:ai"; exit 1; }
files=$(for n in $names; do printf '%s ' "runs/$n/model.pt" "runs/$n/carry.pt" "runs/$n/report.json" "logs/$n.log"; done)
say "$(wc -l <<< "$names") finished blocks; per seed: $(for s in $SEEDS; do printf 's%s %s  ' "$s" "$(grep -c "_s$s\$" <<< "$names")"; done)"
src "cd $R && tar cf - $files logs/stage259_a.log logs/stage259_b.log" | dst "tar xf - -C $T" || { say "STOP: the copy failed"; exit 1; }
there=$(src "cd $R && sha256sum $files | LC_ALL=C sort -k2")
here=$(dst "cd $T && sha256sum $files | LC_ALL=C sort -k2")
if [ -z "$there" ] || [ "$there" != "$here" ]; then
    say "STOP: a copied file differs"
    diff <(echo "$there") <(echo "$here") | head -6
    exit 1
fi
say "$(wc -l <<< "$here") files copied, sha256 equal on both sides"
dst "cd $T/stage259 && echo '$SEEDS' > go_c.tmp && mv go_c.tmp go_c && cat go_c" | sed 's/^/go written: seeds /'
