#!/bin/bash
# Stage 330's shift check: its submission (rules: causal/stage330/NOTES.md, "The shift check"). Only after the user's OK. Checks
# everything, copies the check's three scripts to the checkout's stage330/, then starts wait_shift330.sh.
#   DRY=1 bash submit_shift330.sh          checks only; prints what it would submit
set -euo pipefail
S=$(cd "$(dirname "$0")" && pwd)
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
R=$REPO/$D DRY=${DRY:-0}
FILES="shift330.py job_shift.sh job_shift_score.sh"
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
sha() { sha256sum "$1" | cut -c1-12; }
refuse() { echo "REFUSED: $*"; exit 1; }
grep -q "stage330/shift330.py:$(sha "$S/shift330.py") stage330/score330.py:$(sha "$S/score330.py") " "$S/job_shift_score.sh" || refuse "job_shift_score.sh does not name these scorers"
want="CHECKED"; for f in $FILES; do want="$want $f $(sha "$S/$f")"; done
grep -qxF "$want" "$S/checks_shift.txt" || refuse "checks_shift.txt has no line for these files: $want"
echo "the tests were run on these files"
theirs=$(remote "cd $R && sha256sum $(awk '{printf "%s ", $1}' "$S/cluster_files_shift.txt") | awk '{print \$2, substr(\$1, 1, 12)}'")
while read -r f h; do
    [ "$(awk -v f="$f" '$1 == f {print $2}' <<< "$theirs")" = "$h" ] || refuse "the cluster's $f is not $h"
done < "$S/cluster_files_shift.txt"
echo "the cluster's reused files are the expected ones ($(wc -l < "$S/cluster_files_shift.txt"))"
need="stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv stage317/codes/image_s0.npz"
for x in train val test; do for y in t1 flair ids; do need="$need bank_n4_96/${x}_$y.npy"; done; done
for s in 42:8 1:16 2:8; do need="$need stage305/joined/R512_s${s%:*}.npz stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s${s%:*}_step${s#*:}k.npz"; done
for i in $(seq -w 0 15); do need="$need stage330/curves/F16_g${i}_s42.json stage330/curves/B16_g${i}_s42.json stage305/curves/g${i}_s42.json"; done
missing=$(remote "cd $R/adni && for f in $(echo $need); do test -s \$f || echo \$f; done")
[ -z "$missing" ] || refuse "missing on the cluster: $missing"
echo "the scans, tables and reference codes are there ($(wc -w <<< "$need") files)"
there=$(remote "ls -d $R/adni/stage330/shift 2> /dev/null; ls $R/adni/runs $R/adni/logs" || true)
! grep -qE 'stage330/shift|stage330shift|_j1p5_' <<< "$there" || refuse "the check is already on the cluster"
free=$(remote "df -BG --output=avail $R/adni | tail -n 1" | tr -dc 0-9)
[ "$free" -ge 1000 ] || refuse "only $free GB free on the cluster's disk"
list=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai cannot list jobs: $list"
grep -qiE 'authentication failed|token has expired|runai login' <<< "$list" && refuse "runai is not logged in"
grep -q 'Workload' <<< "$list" || refuse "runai's job list did not come back"
grep -q 'burden-s330-shift' <<< "$list" && refuse "a job of the check exists"
echo "checks passed; $free GB free on the cluster's disk"
if [ "$DRY" = 1 ]; then
    echo "DRY RUN, nothing copied or submitted. wait_shift330.sh would submit, in this order:"
    S330_SHOW=1 bash "$S/wait_shift330.sh"
    exit 0
fi
remote "mkdir -p $R/adni/stage330/shift"
for f in $FILES; do
    scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage330/$f.new"
    [ "$(remote "sha256sum $R/stage330/$f.new" | cut -c1-12)" = "$(sha "$S/$f")" ] || refuse "$f was not copied whole"
    remote "mv $R/stage330/$f.new $R/stage330/$f"
done
cd "$S"
setsid nohup bash -c "$(cat wait_shift330.sh)" wait_shift330.sh > wait_shift.log 2>&1 < /dev/null &
echo $! > wait_shift.pid
echo "copied the scripts; wait_shift330.sh (PID $(cat wait_shift.pid)) submits and watches, log $S/wait_shift.log"
