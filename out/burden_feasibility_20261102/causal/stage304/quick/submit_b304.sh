#!/bin/bash
# Submission of stage 304's bias test (rules R1 to R3 in causal/stage304/NOTES.md), which the user approved on 22 December.
# Checks the inputs, the login, and that no such job or folder exists; copies three files; submits ONE CPU job.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage304/quick/submit_b304.sh      # checks only
set -euo pipefail
cd "$(dirname "$0")/../../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage304/quick
remote() { ssh -o BatchMode=yes -o ConnectTimeout=15 "$HOST" "$@"; }
bash -n $S/job_b304.sh
for f in both304.py bias304.py widths304.py measures.json; do
    grep -q "$f $(sha256sum $S/$f | cut -c1-12)$" $S/job_b304.sh || { echo "the job does not name this $f"; exit 1; }
done
# every module the job checks, checked now on the cluster
grep '^check \$D/' $S/job_b304.sh | grep -v -E 'both304|bias304|widths304|measures.json' | sed "s,^check \$D/,," > /tmp/b304_mods.$$
bad=$(remote "cd $R && while read -r f s; do [ \"\$(sha256sum \$f | cut -c1-12)\" = \"\$s\" ] || echo \$f; done" < /tmp/b304_mods.$$)
n=$(wc -l < /tmp/b304_mods.$$); rm -f /tmp/b304_mods.$$
[ -z "$bad" ] || { echo "not the checked version on the cluster: $bad"; exit 1; }
echo "$n modules on the cluster are the checked ones"
[ "$(remote "sha256sum $R/stage304/quick/widths304.py" | cut -c1-12)" = "$(sha256sum $S/widths304.py | cut -c1-12)" ] || { echo "widths304.py differs on the cluster"; exit 1; }
need="stage281/score.json stage304/quick/result.json stage304/widths/result.json bank_n4_96/train_t1.npy stage105/anchors.csv"
need="$need stage138/freesurfer.csv bank_n4_64/manifest.csv stage112b/demographics.csv stage112b/apoe.csv stage146/tables"
need="$need stage115/upenn_plasma.csv stage115/mmse.csv stage173/tables stage208/tables/ADNI_PICSLASHS_14Dec2026.csv"
X=stage288/exports_ckpt/adni_n4_96_codebatch_predict0_c
for x in 256_20k_j3_aeenc_scanonly_s42_step6k 256_20k_j3_aeenc_scanonly_s1_step8k 256_20k_j3_aeenc_scanonly_s2_step8k \
    128_20k_j3_aeenc_scanonly_s42_step12k 128_20k_j3_aeenc_scanonly_s1_step18k 128_20k_j3_aeenc_scanonly_s2_step12k; do
    need="$need $X$x.npz"
done
for w in 256 128; do for s in 42 1 2; do need="$need stage288/ae/ae96_u${w}_s$s/trained.npz"; done; done
# gate 1, before the job as well: every data file the job names is the one it names
bad=$(grep -E '^check \$(A|\{R\})' $S/job_b304.sh | sed -e "s,^check \${R},stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly," -e "s,^check \$A/,," \
    | remote "cd $R/adni && while read -r f s; do [ \"\$(sha256sum \$f | cut -c1-12)\" = \"\$s\" ] || echo \$f; done")
[ -z "$bad" ] || { echo "not the named data file on the cluster: $bad"; exit 1; }
echo "$(grep -c -E '^check \$(A|\{R\})' $S/job_b304.sh) data files on the cluster are the named ones"
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
remote "test ! -e $R/adni/stage304/bias" || { echo "adni/stage304/bias already exists"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
if grep -q "burden-s304b" <<< "$jobs"; then echo "a burden-s304b job already exists"; exit 1; fi
echo "checks passed: inputs present, logged in, no such job or folder"
[ "${DRY:-0}" = 1 ] && exit 0
remote "mkdir -p $R/stage304/quick $R/adni/stage304/bias $R/adni/logs"
for f in job_b304.sh bias304.py measures.json; do
    scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage304/quick/$f"
    [ "$(sha256sum "$S/$f" | cut -c1-64)" = "$(remote "sha256sum $R/stage304/quick/$f" | cut -c1-64)" ] || { echo "$f copied wrongly"; exit 1; }
done
cmd="cd $REPO && bash $D/stage304/quick/job_b304.sh > $D/adni/logs/stage304b.log 2>&1"
remote "runai training standard submit burden-s304b --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
echo "submitted burden-s304b"
