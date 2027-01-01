#!/bin/bash
# Stage 333's submission (rules: causal/stage333/NOTES.md): three GPU jobs (one seed each), then one CPU scoring job, as the user
# approved on 24 December. Checks everything, copies the stage's four scripts to the checkout's stage333/, then starts wait333.sh.
#   DRY=1 bash submit333.sh          checks only; prints what it would submit
set -euo pipefail
S=$(cd "$(dirname "$0")" && pwd)
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
R=$REPO/$D DRY=${DRY:-0}
FILES="whole333.py score333.py job_train.sh job_score.sh"
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
sha() { sha256sum "$1" | cut -c1-12; }
refuse() { echo "REFUSED: $*"; exit 1; }
grep -q "stage333/whole333.py:$(sha "$S/whole333.py") " "$S/job_train.sh" || refuse "job_train.sh does not name this whole333.py"
grep -q "stage333/score333.py:$(sha "$S/score333.py") " "$S/job_score.sh" || refuse "job_score.sh does not name this score333.py"
want="CHECKED"; for f in $FILES; do want="$want $f $(sha "$S/$f")"; done
grep -qxF "$want" "$S/checks.txt" || refuse "checks.txt has no line for these files: $want"
echo "the tests were run on these files"
theirs=$(remote "cd $R && sha256sum $(awk '{printf "%s ", $1}' "$S/cluster_files.txt") | awk '{print \$2, substr(\$1, 1, 12)}'")
while read -r f h; do
    [ "$(awk -v f="$f" '$1 == f {print $2}' <<< "$theirs")" = "$h" ] || refuse "the cluster's $f is not $h"
done < "$S/cluster_files.txt"
echo "the cluster's reused files are the expected ones ($(wc -l < "$S/cluster_files.txt"))"
E=codebatch_predict0_c512_20k_j3
need="stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv stage317/codes/image_s0.npz"
for x in train val test; do for y in t1 flair ids; do need="$need bank_n4_96/${x}_$y.npy"; done; done
for s in 42:8:16 1:16:10 2:8:12; do
    IFS=: read -r seed old one <<< "$s"
    r=adni_n4_96_${E}_aeenc_scanonly_s$seed f=adni_n4_192_${E}_aeenc5_scanonly_s$seed
    need="$need logs/$r.log runs/$r/report.json stage272/exports_ckpt/${r}_step${old}k.npz stage272/exports_ckpt/${r}_step20k.npz stage272/curves/R_s$seed.json"
    need="$need stage290/exports/${f}_step${one}k.npz stage276/exports/${f}_step20k.npz stage290/curves/R1_s$seed.json"
done
missing=$(remote "cd $R/adni && for f in $(echo $need); do test -s \$f || echo \$f; done")
[ -z "$missing" ] || refuse "missing on the cluster: $missing"
echo "the scans, tables, reference codes and R's logs are there ($(wc -w <<< "$need") files)"
there=$(remote "ls -d $R/stage333 $R/adni/stage333 2> /dev/null; ls $R/adni/runs $R/adni/logs" || true)
! grep -qE '/stage333$|stage333_|_c512_20k_j1p5_' <<< "$there" || refuse "stage 333 is already on the cluster"
free=$(remote "df -BG --output=avail $R/adni | tail -n 1" | tr -dc 0-9)
[ "$free" -ge 1000 ] || refuse "only $free GB free on the cluster's disk"
list=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai cannot list jobs: $list"
grep -qiE 'authentication failed|token has expired|runai login' <<< "$list" && refuse "runai is not logged in"
grep -q 'Workload' <<< "$list" || refuse "runai's job list did not come back"
grep -q 'burden-s333' <<< "$list" && refuse "a job of stage 333 exists"
echo "checks passed; $free GB free on the cluster's disk"
if [ "$DRY" = 1 ]; then
    echo "DRY RUN, nothing copied or submitted. wait333.sh would submit, in this order:"
    S333_SHOW=1 bash "$S/wait333.sh"
    exit 0
fi
remote "mkdir -p $R/stage333 $R/adni/stage333"
for f in $FILES; do
    scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage333/$f.new"
    [ "$(remote "sha256sum $R/stage333/$f.new" | cut -c1-12)" = "$(sha "$S/$f")" ] || refuse "$f was not copied whole"
    remote "mv $R/stage333/$f.new $R/stage333/$f"
done
cd "$S"
setsid nohup bash -c "$(cat wait333.sh)" wait333.sh > wait.log 2>&1 < /dev/null &
echo $! > wait.pid
echo "copied the scripts; wait333.sh (PID $(cat wait.pid)) submits and watches, log $S/wait.log"
