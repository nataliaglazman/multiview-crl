#!/bin/bash
# Stage 300's masked banks (rules in causal/stage300/NOTES.md, written 21 Dec 18:49 before any code or result). For
# each parcel without a stage 293 bank: write the bank on the PC with stage 293's mask293.py (unchanged; it checks gate
# M as it writes and exits non-zero if the check fails), keep its manifest in banks/, copy the bank to the cluster
# checkout (rsync, compressed; the latents, cells and graph stay relative links to the cluster's main bank), compare
# every scan's and the manifest's checksum, every link and the file list with the PC's, and only then remove the PC
# copy: the PC has room for one bank at a time, not fourteen. A bank already on the cluster that matches its kept
# manifest is skipped, so the script can be run again after a stop.
#   bash out/burden_feasibility_20261102/causal/stage300/banks300.sh [gNN ...]      # default: the 14 parcels
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage300
HOST=${HOST:-aicheadnode}
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
PARCELS=${*:-g00 g01 g02 g03 g04 g05 g06 g07 g08 g11 g12 g13 g14 g15}
LINKED="causal_adj.npy train_vox.npy train_zc.npy train_cells.npy val_vox.npy val_zc.npy val_cells.npy test_vox.npy test_zc.npy test_cells.npy"
FILES="manifest.json train_t1_04.npy train_flair.npy val_t1_04.npy val_flair.npy test_t1_04.npy test_flair.npy"
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
listing() { echo "cd $1 && sha256sum $FILES && for f in $LINKED; do echo \"\$f -> \$(readlink \$f)\"; done && ls | LC_ALL=C sort"; }
[ "$(sha256sum $D/causal/stage293/mask293.py | cut -c1-12)" = 72cc9b5a460f ] || { echo "mask293.py changed"; exit 1; }
here=$(cd $D/bank_causal_nofield_fixedpos && sha256sum $LINKED)
there=$(remote "cd $R/bank_causal_nofield_fixedpos && sha256sum $LINKED")
[ "$here" = "$there" ] || { echo "the cluster's main bank differs in its latents, cells or graph"; exit 1; }
echo "$(date '+%F %T') the main bank's latents, lesion cells and graph are the same on the cluster"
mkdir -p $S/banks $S/logs
for p in $PARCELS; do
    case $p in g09 | g10) echo "REFUSED: $p has stage 293's bank"; exit 1 ;; g0[0-8] | g1[1-5]) ;; *) echo "REFUSED: $p"; exit 1 ;; esac
    b=bank_causal_nofield_fixedpos_$p
    if [ -e $S/banks/manifest_$p.json ] && remote "test -e $R/$b/manifest.json"; then
        want=$(sha256sum $S/banks/manifest_$p.json | cut -c1-64)
        there=$(remote "sha256sum $R/$b/manifest.json" | cut -c1-64)
        sums=$($PY -c "
import json, sys
m = json.load(open('$S/banks/manifest_$p.json'))
print('\n'.join(f'{r[\"sha256\"]}  {n}' for n, r in sorted(m['files'].items())))")
        theirs=$(remote "cd $R/$b && sha256sum $(echo $FILES | cut -d' ' -f2-)" | LC_ALL=C sort -k2)
        if [ "$want" = "$there" ] && [ "$(LC_ALL=C sort -k2 <<< "$sums")" = "$theirs" ]; then
            echo "$(date '+%F %T') $p: already on the cluster with its manifest's checksums; skipped"
            continue
        fi
        echo "$p: the cluster's copy does not match the kept manifest"; exit 1
    fi
    [ ! -e $D/$b ] || { echo "$D/$b exists on the PC"; exit 1; }
    remote "test ! -e $R/$b" || { echo "$R/$b exists on the cluster"; exit 1; }
    free=$(df --output=avail -B1G $D | tail -n 1 | tr -d ' ')
    [ "$free" -ge 5 ] || { echo "only ${free} GB free on the PC"; exit 1; }
    "$PY" $D/causal/stage293/mask293.py write $p > $S/logs/mask_$p.log 2>&1 \
        || { echo "mask293.py write $p failed (gate M or an error): $S/logs/mask_$p.log"; exit 1; }
    grep -qx "gate M $p: passes" $S/logs/mask_$p.log || { echo "no gate M line for $p"; exit 1; }
    cp $D/$b/manifest.json $S/banks/manifest_$p.json
    rsync -a -z -e "ssh -o BatchMode=yes" "$D/$b/" "$HOST:$R/$b/"
    here=$(bash -c "$(listing $D/$b)")
    there=$(remote "$(listing $R/$b)")
    [ "$here" = "$there" ] || { echo "the cluster's $b is not the PC's; the PC copy is kept"; exit 1; }
    rm -r -- "${D:?}/$b"
    echo "$(date '+%F %T') $p: written (gate M passes), copied, its six scans and manifest have the PC's checksums, its ten links are the PC's; the PC copy removed"
done
echo "$(date '+%F %T') BANKS DONE"
