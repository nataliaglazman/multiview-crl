#!/bin/bash
# Stage 334's submission (rules: causal/stage334/NOTES.md): six GPU jobs (arms H and Z, three seeds each), then one CPU scoring job, as
# the user approved on 24 December. Checks everything, copies the stage's four scripts to the checkout's stage334/, then starts wait334.sh.
#   DRY=1 bash submit334.sh          checks only; prints what it would submit
set -euo pipefail
S=$(cd "$(dirname "$0")" && pwd)
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
R=$REPO/$D DRY=${DRY:-0}
FILES="whole334.py score334.py job_train.sh job_score.sh"
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
sha() { sha256sum "$1" | cut -c1-12; }
refuse() { echo "REFUSED: $*"; exit 1; }
[ $# -eq 0 ] || refuse "unknown words: $* (a dry run is DRY=1 in front)"
grep -q "stage334/whole334.py:$(sha "$S/whole334.py") " "$S/job_train.sh" || refuse "job_train.sh does not name this whole334.py"
grep -q "stage334/score334.py:$(sha "$S/score334.py") " "$S/job_score.sh" || refuse "job_score.sh does not name this score334.py"
want="CHECKED"; for f in $FILES; do want="$want $f $(sha "$S/$f")"; done
grep -qxF "$want" "$S/checks.txt" || refuse "checks.txt has no line for these files: $want"
echo "the tests were run on these files"
theirs=$(remote "cd $R && sha256sum $(awk '{printf "%s ", $1}' "$S/cluster_files.txt") | awk '{print \$2, substr(\$1, 1, 12)}'")
while read -r f h; do
    [ "$(awk -v f="$f" '$1 == f {print $2}' <<< "$theirs")" = "$h" ] || refuse "the cluster's $f is not $h"
done < "$S/cluster_files.txt"
echo "the cluster's reused files are the expected ones ($(wc -l < "$S/cluster_files.txt"))"
E=codebatch_predict0_c512_20k
need="stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv stage317/codes/image_s0.npz stage333/parts/image_s0.pkl"
for x in train val test; do for y in t1 flair ids; do need="$need bank_n4_96/${x}_$y.npy"; done; done
for s in 42:8:14000:16 1:16:12000:10 2:8:06000:12; do
    IFS=: read -r seed old mid one <<< "$s"
    r=adni_n4_96_${E}_j3_aeenc_scanonly_s$seed n=adni_n4_96_${E}_j1p5_aeenc_scanonly_s$seed f=adni_n4_192_${E}_j3_aeenc5_scanonly_s$seed
    need="$need logs/$n.log runs/$n/report.json stage333/curves/s$seed.json stage333/exports/${n}_step$mid.npz stage333/exports/${n}_step20000.npz"
    need="$need stage272/exports_ckpt/${r}_step${old}k.npz stage272/exports_ckpt/${r}_step20k.npz stage290/exports/${f}_step${one}k.npz stage276/exports/${f}_step20k.npz"
    for x in C512 C512at20 S512 F512 F512at20; do need="$need stage333/parts/${x}_s$seed.pkl"; done
done
missing=$(remote "cd $R/adni && for f in $(echo $need); do test -s \$f || echo \$f; done")
[ -z "$missing" ] || refuse "missing on the cluster: $missing"
echo "the scans, tables, reference codes, stage 333's reads and S's logs are there ($(wc -w <<< "$need") files)"
there=$(remote "ls -d $R/stage334 $R/adni/stage334 2> /dev/null; ls $R/adni/runs $R/adni/logs" || true)
grep -q '_c512_20k_j1p5_' <<< "$there" || refuse "the list of runs did not come back"
! grep -qE '/stage334$|stage334_|_c512_20k_j0(p75)?_' <<< "$there" || refuse "stage 334 is already on the cluster"
free=$(remote "df -BG --output=avail $R/adni | tail -n 1" | tr -dc 0-9)
[ "$free" -ge 1000 ] || refuse "only $free GB free on the cluster's disk"
list=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai cannot list jobs: $list"
grep -qiE 'authentication failed|token has expired|runai login' <<< "$list" && refuse "runai is not logged in"
grep -q 'Workload' <<< "$list" || refuse "runai's job list did not come back"
grep -q 'burden-s334' <<< "$list" && refuse "a job of stage 334 exists"
echo "checks passed; $free GB free on the cluster's disk"
if [ "$DRY" = 1 ]; then
    echo "DRY RUN, nothing copied or submitted. wait334.sh would submit, in this order:"
    S334_SHOW=1 bash "$S/wait334.sh"
    exit 0
fi
remote "mkdir -p $R/stage334 $R/adni/stage334"
for f in $FILES; do
    scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage334/$f.new"
    [ "$(remote "sha256sum $R/stage334/$f.new" | cut -c1-12)" = "$(sha "$S/$f")" ] || refuse "$f was not copied whole"
    remote "mv $R/stage334/$f.new $R/stage334/$f"
done
cd "$S"
setsid nohup bash -c "$(cat wait334.sh)" wait334.sh > wait.log 2>&1 < /dev/null &
echo $! > wait.pid
echo "copied the scripts; wait334.sh (PID $(cat wait.pid)) submits and watches, log $S/wait.log"
