#!/bin/bash
# Stage 259, the move to CREATE (19 Dec; the user: "can you run the synthetic dataset on the create cluster instead"):
# copies the 20,000-subject synthetic bank from the Run:ai cluster to CREATE's scratch through this PC (the two
# clusters do not reach each other), then compares the sha256 of every file on both sides. The bank's validation and
# test files are links into the main bank, so those files of the main bank are copied too (not its training arrays).
# Synthetic data only. CREATE is reached through the lasting connection opened beforehand (ControlPath below).
#   bash causal/stage259/create/copy_bank.sh
set -uo pipefail
CM=/run/user/$(id -u)/cm-create
R=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102
T=/scratch/users/k24058220/crl-2/multiview-crl/out/burden_feasibility_20261102
src() { ssh -o BatchMode=yes -o ConnectTimeout=30 aicheadnode "$1"; }
dst() { ssh -o BatchMode=yes -o ConnectTimeout=30 -o ControlPath="$CM" create "$1" 2> /dev/null; }
MAIN="bank_causal_nofield_fixedpos/val_*.npy bank_causal_nofield_fixedpos/test_*.npy bank_causal_nofield_fixedpos/basis_*.npz"
MAIN="$MAIN bank_causal_nofield_fixedpos/causal_adj.npy"
LIST="{ ls $MAIN; find bank_causal_nofield_fixedpos_n20k -type f; } | LC_ALL=C sort"
echo "$(date '+%F %T') the main bank's validation and test files"
src "cd $R && tar cf - $MAIN" | dst "mkdir -p $T && tar xf - -C $T" || { echo "FAILED: main bank files"; exit 1; }
echo "$(date '+%F %T') the 20,000-subject bank"
src "cd $R && tar cf - bank_causal_nofield_fixedpos_n20k" | dst "tar xf - -C $T" || { echo "FAILED: the 20,000-subject bank"; exit 1; }
echo "$(date '+%F %T') copied; checksums on both sides"
there=$(src "cd $R && $LIST | xargs sha256sum")
here=$(dst "cd $T && $LIST | xargs sha256sum")
echo "files: $(wc -l <<< "$there") on Run:ai, $(wc -l <<< "$here") on CREATE"
if [ -n "$there" ] && [ "$there" = "$here" ]; then
    echo "$(date '+%F %T') IDENTICAL: every file has the same sha256 on both sides"
    dst "cd $T && ls -la bank_causal_nofield_fixedpos_n20k | head -40; du -sh bank_causal_nofield_fixedpos_n20k bank_causal_nofield_fixedpos"
else
    echo "$(date '+%F %T') DIFFERENT:"
    diff <(echo "$there") <(echo "$here") | head -10
    exit 1
fi
