#!/bin/bash
# Submission of stage 304's quick check Q (rule in causal/stage304/NOTES.md), which the user asked for on 22 December.
# Checks the inputs, the login, and that no such job or folder exists; copies two files; submits ONE CPU job.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage304/quick/submit_q304.sh      # checks only
set -euo pipefail
cd "$(dirname "$0")/../../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage304/quick
remote() { ssh -o BatchMode=yes -o ConnectTimeout=15 "$HOST" "$@"; }
bash -n $S/job_q304.sh
grep -q "both304.py $(sha256sum $S/both304.py | cut -c1-12)$" $S/job_q304.sh || { echo "the job does not name this both304.py"; exit 1; }
# every module the job checks, checked now on the cluster
grep '^check \$D/' $S/job_q304.sh | grep -v both304 | sed "s,^check \$D/,," > /tmp/q304_mods.$$
bad=$(remote "cd $R && while read -r f s; do [ \"\$(sha256sum \$f | cut -c1-12)\" = \"\$s\" ] || echo \$f; done" < /tmp/q304_mods.$$)
n=$(wc -l < /tmp/q304_mods.$$); rm -f /tmp/q304_mods.$$
[ -z "$bad" ] || { echo "not the checked version on the cluster: $bad"; exit 1; }
echo "$n modules on the cluster are the checked ones"
RRUN=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s
need="stage281/score.json bank_n4_96/train_t1.npy bank_n4_96/basis_t1.npz bank_n4_96/basis_flair.npz stage105/anchors.csv"
need="$need stage138/freesurfer.csv bank_n4_64/manifest.csv stage112b/demographics.csv stage112b/apoe.csv stage146/tables"
need="$need stage115/upenn_plasma.csv stage115/mmse.csv stage173/tables stage208/tables/ADNI_PICSLASHS_14Dec2026.csv"
need="$need stage272/exports_ckpt/${RRUN}42_step8k.npz stage272/exports_ckpt/${RRUN}1_step16k.npz"
need="$need stage272/exports_ckpt/${RRUN}2_step8k.npz"
for s in 42 1 2; do need="$need stage175/ae96_u512_s$s/trained.npz"; done
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
remote "test ! -e $R/adni/stage304 && test ! -e $R/stage304" || { echo "a stage 304 folder already exists"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
if grep -q "burden-s304" <<< "$jobs"; then echo "a burden-s304 job already exists"; exit 1; fi
echo "checks passed: inputs present, logged in, no stage 304 job or folder"
[ "${DRY:-0}" = 1 ] && exit 0
remote "mkdir -p $R/stage304/quick $R/adni/stage304/quick $R/adni/logs"
for f in job_q304.sh both304.py; do
    scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage304/quick/$f"
    [ "$(sha256sum "$S/$f" | cut -c1-64)" = "$(remote "sha256sum $R/stage304/quick/$f" | cut -c1-64)" ] || { echo "$f copied wrongly"; exit 1; }
done
cmd="cd $REPO && bash $D/stage304/quick/job_q304.sh > $D/adni/logs/stage304q.log 2>&1"
remote "runai training standard submit burden-s304q --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
echo "submitted burden-s304q"
