#!/bin/bash
# Stage 330 submission (rules: causal/stage330/NOTES.md). Only after the user's OK for that round. Checks everything, copies
# this stage's scripts and the region maps to the checkout's stage330/, then starts wait330.sh, which submits the round's
# jobs in order (the cut, the training, the scoring) and brings the aggregates back.
#   DRY=1 bash submit330.sh 1          round 1: the cut (CPU), 24 V100 jobs (seed 42, all four arms), the scoring (CPU)
#   DRY=1 bash submit330.sh 2 F16      round 2: seeds 1 and 2 of the chosen arm, the scoring
# DRY=1: checks only; prints what it would submit.
set -euo pipefail
S=$(cd "$(dirname "$0")" && pwd)
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
R=$REPO/$D DRY=${DRY:-0} ROUND=${1:?usage: submit330.sh 1 | 2 ARM} PY=/home/ng24/miniconda3/envs/monai_env/bin/python
FILES="window330.py curve330.py score330.py job_cut.sh job_train.sh job_score.sh maps330.npz"
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
sha() { sha256sum "$1" | cut -c1-12; }
refuse() { echo "REFUSED: $*"; exit 1; }
case "$ROUND $#" in "1 1") arms="F16 B16 F64 B64" seeds=42 ;; "2 2") arms=$2 seeds="1 2" ;; *) refuse "round $ROUND with $# arguments" ;; esac
case " F16 F64 " in *" ${2:-F16} "*) ;; *) refuse "round 2 trains F16 or F64, not $2" ;; esac
# the round's training jobs: NAME ARM SEED REGIONS, four large or eight small regions side by side
jobs=$S/jobs_r$ROUND.txt
for arm in $arms; do
    for s in $seeds; do
        [ "${arm#?}" = 16 ] && k=4 || k=8
        for ((a = 0; a < ${arm#?}; a += k)); do
            printf 'burden-s330-%s-s%s-%02d %s %s%s\n' "$(tr FB fb <<< "$arm")" "$s" $((a / k)) "$arm" "$s" "$(printf ' g%02d' $(seq $a $((a + k - 1))))"
        done
    done
done > "$jobs"
runs=$(awk '{n += NF - 3} END {print n}' "$jobs")
echo "round $ROUND: $(wc -l < "$jobs") training jobs, $runs runs"
grep -q "stage330/window330.py:$(sha "$S/window330.py") " "$S/job_train.sh" && grep -q "= $(sha "$S/window330.py") \]" "$S/job_cut.sh" || refuse "a job does not name this window330.py"
grep -q "stage330/score330.py:$(sha "$S/score330.py") " "$S/job_score.sh" || refuse "job_score.sh does not name this score330.py"
want="CHECKED"; for f in $FILES; do want="$want $f $(sha "$S/$f")"; done
grep -qxF "$want" "$S/checks.txt" || refuse "checks.txt has no line for these files: $want"
echo "the tests were run on these files"
theirs=$(remote "cd $R && sha256sum $(awk '{printf "%s ", $1}' "$S/cluster_files.txt") | awk '{print \$2, substr(\$1, 1, 12)}'")
while read -r f h; do
    [ "$(awk -v f="$f" '$1 == f {print $2}' <<< "$theirs")" = "$h" ] || refuse "the cluster's $f is not $h"
done < "$S/cluster_files.txt"
echo "the cluster's reused files are the expected ones ($(wc -l < "$S/cluster_files.txt"))"
for pair in GEO16:stage156/work/parcels.npz GEO64:stage212/parcels212.npz; do
    crc() { awk -v n="${pair%%:*}.npy" '$NF == n {print $(NF - 1)}'; }
    a=$(remote "unzip -v $R/adni/${pair##*:}" | crc) b=$(unzip -v "$S/maps330.npz" | crc)
    [ -n "$a" ] && [ "$a" = "$b" ] || refuse "maps330.npz's ${pair%%:*} ($b) is not the cluster's ($a)"
done
echo "both region maps are the cluster's"
need="stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv stage317/codes/image_s0.npz"
for x in train val test; do for y in t1 flair ids; do need="$need bank_n4_192/${x}_$y.npy bank_n4_96/${x}_$y.npy"; done; done
for s in 42:8:16 1:16:10 2:8:12; do
    IFS=: read -r s k1 k2 <<< "$s"
    need="$need stage305/joined/R512_s$s.npz stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s${s}_step${k1}k.npz
        stage290/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s${s}_step${k2}k.npz"
done
missing=$(remote "cd $R/adni && for f in $(echo $need); do test -s \$f || echo \$f; done")
[ -z "$missing" ] || refuse "missing on the cluster: $missing"
echo "the scans, tables and reference codes are there ($(wc -w <<< "$need") files)"
there=$(remote "ls -d $R/stage330 $R/adni/stage330 2> /dev/null; ls $R/adni/runs $R/adni/logs" || true)
if [ "$ROUND" = 1 ]; then
    ! grep -qE 'stage330|_n4_192_[FB](16|64)_g' <<< "$there" || refuse "stage 330 is already on the cluster"
else
    remote "test -e $R/adni/stage330/DONE_cut" || refuse "the regions are not cut"
    ! grep -qE "_n4_192_$2_g[0-9]+_.*_s[12]\$" <<< "$there" || refuse "a round 2 run exists on the cluster"
fi
free=$(remote "df -BG --output=avail $R/adni | tail -n 1" | tr -dc 0-9)
[ "$free" -ge 1000 ] || refuse "only $free GB free on the cluster's disk"
list=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai cannot list jobs: $list"
grep -qiE 'authentication failed|token has expired|runai login' <<< "$list" && refuse "runai is not logged in"
grep -q 'Workload' <<< "$list" || refuse "runai's job list did not come back"
grep -q 'burden-s330-' <<< "$list" && [ "$ROUND" = 1 ] && refuse "a burden-s330 job exists"
echo "checks passed; $free GB free on the cluster's disk"
if [ "$DRY" = 1 ]; then
    echo "DRY RUN, nothing copied or submitted. wait330.sh would submit, in this order:"
    S330_SHOW=1 bash "$S/wait330.sh" "$ROUND"
    exit 0
fi
remote "mkdir -p $R/stage330 $R/adni/stage330 $R/adni/logs"
for f in $FILES; do
    scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage330/$f.new"
    [ "$(remote "sha256sum $R/stage330/$f.new" | cut -c1-12)" = "$(sha "$S/$f")" ] || refuse "$f was not copied whole"
    remote "mv $R/stage330/$f.new $R/stage330/$f"
done
cd "$S"
setsid nohup bash -c "$(cat wait330.sh)" wait330.sh "$ROUND" > "wait_r$ROUND.log" 2>&1 < /dev/null &
echo $! > wait.pid
echo "copied the scripts; wait330.sh (PID $(cat wait.pid)) submits and watches, log $S/wait_r$ROUND.log"
