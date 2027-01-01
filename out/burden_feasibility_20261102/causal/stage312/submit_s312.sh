#!/bin/bash
# Submits one CPU job of stage 309 or 312, which the user asked for on 22 December ("yes run both of those cpu jobs"). Checks the files,
# the login, and that no such job or folder exists; copies the code; submits ONE CPU job. submit_w304.sh, adapted.
#   DRY=1 bash submit_sNNN.sh      # checks only
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
N=312
MAIN=breakdown312.py
S=$D/causal/stage$N
remote() { ssh -o BatchMode=yes -o ConnectTimeout=15 "$HOST" "$@"; }
bash -n $S/job_s$N.sh
grep -q "$MAIN $(sha256sum $S/$MAIN | cut -c1-12)$" $S/job_s$N.sh || { echo "the job does not name this $MAIN"; exit 1; }
grep '^check \$D/' $S/job_s$N.sh | grep -v "stage$N/" | sed "s,^check \$D/,," > /tmp/s${N}_mods.$$
bad=$(remote "cd $R && while read -r f s; do [ \"\$(sha256sum \$f | cut -c1-12)\" = \"\$s\" ] || echo \$f; done" < /tmp/s${N}_mods.$$)
n=$(wc -l < /tmp/s${N}_mods.$$); rm -f /tmp/s${N}_mods.$$
[ -z "$bad" ] || { echo "not the checked version on the cluster: $bad"; exit 1; }
echo "$n modules on the cluster are the checked ones"
RUN=adni_n4_96_codebatch_predict0_c
need="stage272/exports_ckpt/${RUN}512_20k_j3_aeenc_scanonly_s42_step8k.npz stage272/exports_ckpt/${RUN}512_20k_j3_aeenc_scanonly_s1_step16k.npz"
need="$need stage272/exports_ckpt/${RUN}512_20k_j3_aeenc_scanonly_s2_step8k.npz"
for s in 42 1 2; do need="$need stage175/ae96_u512_s$s/trained.npz"; done
if [ $N = 309 ]; then
    for k in aeenc aerecon; do for s in 42 1 2; do
        need="$need stage251/exports/${RUN}512_20k_j3_${k}_s$s.npz stage251/exports_10k/${RUN}512_20k_j3_${k}_s${s}_step10k.npz"
    done; done
else
    for x in 256_20k_j3_aeenc_scanonly_s42_step6k 256_20k_j3_aeenc_scanonly_s1_step8k 256_20k_j3_aeenc_scanonly_s2_step8k \
        128_20k_j3_aeenc_scanonly_s42_step12k 128_20k_j3_aeenc_scanonly_s1_step18k 128_20k_j3_aeenc_scanonly_s2_step12k \
        64_20k_j3_aeenc_scanonly_s42_step8k 64_20k_j3_aeenc_scanonly_s1_step12k 64_20k_j3_aeenc_scanonly_s2_step10k; do
        need="$need stage288/exports_ckpt/$RUN$x.npz"
    done
    for s in 42 1 2; do need="$need stage288/ae/ae96_u256_s$s/trained.npz stage288/ae/ae96_u128_s$s/trained.npz stage175/ae96_u64_s$s/trained.npz"; done
    need="$need stage281/score.json stage288/score.json stage304/widths/result.json stage304/widths/parts/w128_whole_both_R.npz"
    need="$need stage304/widths/parts/w128_whole_both_A.npz stage304/widths/parts/w256_whole_T1_A.npz stage304/quick/parts/whole_FLAIR_R.npz bank_n4_96/train_t1.npy stage105/anchors.csv stage138/freesurfer.csv"
    need="$need bank_n4_64/manifest.csv stage112b/demographics.csv stage112b/apoe.csv stage146/tables stage115/upenn_plasma.csv"
    need="$need stage115/mmse.csv stage173/tables stage208/tables/ADNI_PICSLASHS_14Dec2026.csv"
fi
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
remote "test ! -e $R/adni/stage$N && test ! -e $R/stage$N" || { echo "stage$N/ or adni/stage$N already exists"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
if grep -q "burden-s$N" <<< "$jobs"; then echo "a burden-s$N job already exists"; exit 1; fi
echo "checks passed: $(wc -w <<< "$need") inputs present, logged in, no such job or folder"
[ "${DRY:-0}" = 1 ] && exit 0
remote "mkdir -p $R/stage$N $R/adni/stage$N $R/adni/logs"
for f in job_s$N.sh $MAIN types.json; do
    scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage$N/$f"
    [ "$(sha256sum "$S/$f" | cut -c1-64)" = "$(remote "sha256sum $R/stage$N/$f" | cut -c1-64)" ] || { echo "$f copied wrongly"; exit 1; }
done
cmd="cd $REPO && bash $D/stage$N/job_s$N.sh > $D/adni/logs/stage$N.log 2>&1"
remote "runai training standard submit burden-s$N --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
echo "submitted burden-s$N"
