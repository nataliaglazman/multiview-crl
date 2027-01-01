#!/bin/bash
# Stage 326's region runs of 50,000 steps on Run:ai (the user's OK for up to 160: "Run it all", 23 Dec 09:41, if the pilot shows the loss,
# and "Train longer", 23 Dec 12:03). Two parts (NOTES.md, 23 Dec 20:28):
#   submit326.sh TAG first     g01 and g09, which contain the spot: 20 jobs
#   submit326.sh TAG rest      the other 14 regions, once first326.py says that they follow and the user has said yes: 140 jobs, or 70 if one kind of
#                              batches was ruled out (NOTES.md, 24 Dec)
# Stage 300's submit300.sh for this stage. Checks first: the pilots' rule allows the test; the scans' gate and the regions; the trainer, its
# restart helpers, the code reader and every repository file they import are the same on the cluster; the tests; no run or job of this part
# exists. Then copies job326.sh, codes326.py and the manifests, and submits the jobs (one V100 and 8 cores each), seed by seed.
#   DRY=1 bash causal/stage326/submit326.sh s326a40 first      checks only, and prints what it would do
set -euo pipefail
cd "${ROOT:-/home/ng24/projects/multiview-crl}"   # ROOT: only for a rehearsal
TAG=${1:?usage: submit326.sh TAG first|rest} PART=${2:?first or rest}
[ $# = 2 ] || { echo "REFUSED: two words only, TAG and first or rest; a check without sending is DRY=1 in front of the command"; exit 1; }
case $PART in first) REG="01 09" ;; rest) REG="00 02 03 04 05 06 07 08 10 11 12 13 14 15" ;; *) echo "first or rest, not $PART"; exit 1 ;; esac
ANY="g($(tr ' ' '|' <<< "$REG"))" JOB=burden-s326-${TAG#s326} KINDS="random alike"
D=out/burden_feasibility_20261102
S=$D/causal/stage326
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
PY=$HOME/miniconda3/envs/monai_env/bin/python
BANKPY=36221d298b6e   # the cluster's bank.py, the 24 Nov version: stage 300 showed that what the code reader takes from it is equal
EXCLUDE="--exclude-node dgxa100-a --exclude-node dgxa100-b --exclude-node dgxa100-c --exclude-node dgxa100-d --exclude-node h1 --exclude-node h2 --exclude-node h3"
DRY=${DRY:-0}
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
refuse() { echo "REFUSED: $*"; exit 1; }
same() { [ "$(sha256sum "$1" | cut -c1-64)" = "$(remote "sha256sum $2" | cut -c1-64)" ] || refuse "$2 is not the PC's $1"; }
if why=$(bash $S/allowed326.sh $TAG); then echo "the pilots allow the test: $why"
elif [ "$DRY" = 1 ]; then echo "(dry run: the pilots do not allow the test: $why)"
else refuse "the pilots do not allow the test: $why"; fi
if [ $PART = rest ]; then
    if grep -qx "  THE FIRST PART: the other 14 regions follow" $S/run/first_$TAG.txt 2> /dev/null; then echo "the first part says that the other 14 regions follow"
    elif [ "$DRY" = 1 ]; then echo "(dry run: the first part does not say that the other 14 regions follow)"
    else refuse "the first part does not say that the other 14 regions follow"; fi
    if [ -e $S/run/first_$TAG.txt ]; then KINDS=$(sed -n 's/^  KINDS THAT FOLLOW: //p' $S/run/first_$TAG.txt); fi
    case $KINDS in "random alike" | "alike random" | alike | random) ;; *) refuse "which kinds of batches follow? the first part says '$KINDS'" ;; esac
    chosen=$(cat $S/gates/$TAG/word_rest.txt 2> /dev/null || true)
    if [ "$(tr -d '[:space:]' <<< "$chosen" | wc -c)" -ge 20 ]; then echo "the user: $chosen"
    elif [ "$DRY" = 1 ]; then echo "(dry run: the user's yes to the other 14 regions is not on file)"
    else refuse "the user's yes to the other 14 regions is not on file (gates/$TAG/word_rest.txt)"; fi
fi
python3 $S/test_rules326.py > /dev/null || refuse "test_rules326.py fails"
why=$(python3 $S/gate_ok326.py $TAG $PART) || refuse "$why"
echo "$why"
for k in $REG; do grep -q " g$k: cut (the gate passes), copied, checksums equal" $S/logs/banks_$TAG.log || refuse "banks326.sh has not finished region g$k"; done
there=$(remote "cd $R && sha256sum $(for k in $REG; do printf '%s ' bank_causal_nofield_fixedpos_${TAG}_g$k/manifest.json; done)" | awk '{print $1}')
kept=$(for k in $REG; do sha256sum $S/banks/manifest_${TAG}_g$k.json; done | awk '{print $1}')
[ "$kept" = "$there" ] && [ "$(wc -l <<< "$kept")" = "$(wc -w <<< "$REG")" ] || refuse "the manifests on the cluster are not the kept ones"
echo "the $(wc -w <<< "$REG") regions of this part are on the cluster with the kept manifests"
closure() { # FILE: every repository file it imports, "sha path" a line (stage 300's)
    PYTHONPATH=$D/causal/stage267:$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=2 "$PY" - "$1" <<'PY'
import hashlib, importlib.util, sys
from pathlib import Path
target = sys.argv[1]
sys.argv = [target]
spec = importlib.util.spec_from_file_location("target", target)
spec.loader.exec_module(importlib.util.module_from_spec(spec))
root = Path(".").resolve()
for mod in list(sys.modules.values()):
    f = getattr(mod, "__file__", None)
    if f and f.endswith(".py") and root in Path(f).resolve().parents and Path(f).resolve().exists():
        p = Path(f).resolve()
        print(hashlib.sha256(p.read_bytes()).hexdigest(), p.relative_to(root))
PY
}
for f in stage301/run_resumable.sh stage301/resume301.py stage277/bundle277.py; do same $D/causal/$f $R/$f; done
echo "stage 301's restart helpers and stage 277's loader are the same on the cluster"
for target in $D/causal/stage301/warm.py $D/causal/stage267/warm.py $S/codes326.py; do
    [ $target = $S/codes326.py ] || same $target "$REPO/${target/causal\//}"   # codes326.py itself is copied below
    here=$(closure $target | sed -e "s#^\([0-9a-f]* \)$D/causal/#\1$D/#" | LC_ALL=C sort -k2 -u)
    [ "$(wc -l <<< "$here")" -ge 30 ] || refuse "the import list of $target looks short"
    there=$(remote "cd $REPO && sha256sum $(awk '{print $2}' <<< "$here" | tr '\n' ' ')" 2> /dev/null | sed 's/  / /' | LC_ALL=C sort -k2) || true
    differ=$(diff <(echo "$here") <(echo "$there") | grep '^[<>]' | awk '{print $3}' | sort -u) || true
    if [ "$differ" = "$D/bank.py" ] && [ "$(remote "sha256sum $R/bank.py" | cut -c1-12)" = $BANKPY ]; then differ=; but=", but for bank.py (the version stage 300 checked)"; else but=; fi
    [ -z "$differ" ] || refuse "imported by $target, not the same on the cluster: $differ"
    echo "${target##*/} and the $(wc -l <<< "$here") repository files it imports are the same on the cluster$but"
done
runs=$(remote "ls $R/runs $R/logs; ls $R/stage326 $R/stage326/bundles 2> /dev/null || true")
if grep -qE "${TAG}_$ANY" <<< "$runs"; then refuse "a run, mark or code of this part exists on the cluster"; fi
mine=$(ls $D/runs $D/logs)
if grep -qE "_${TAG}_$ANY" <<< "$mine"; then refuse "a region run of this part exists on the PC"; fi
jobs=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai cannot list jobs: $jobs"
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then refuse "runai is not logged in"; fi
grep -q 'Workload' <<< "$jobs" || refuse "runai's job list did not come back"
if grep -qE "$JOB-$ANY-" <<< "$jobs"; then refuse "a job of this part exists"; fi
echo "$(date '+%F %T') checks passed: no run, mark or job of this part exists"
LIST=$S/run/submit_${TAG}_$PART.txt
mkdir -p $S/run
{   # one list, run on the cluster's login node: separate logins would take long
    for s in 6 7 8 9 10; do for kind in $KINDS; do for k in $REG; do
        name=$JOB-g$k-${kind:0:1}$s
        cmd="cd $REPO && bash $D/stage326/job326.sh $TAG g$k $kind $s >> $D/stage326/logs/job_${TAG}_g${k}_${kind}_s$s.log 2>&1"
        echo "runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $EXCLUDE" \
            "--gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 --cpu-memory-request 16G --cpu-memory-limit 32G --backoff-limit 50" \
            "--host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\" < /dev/null || echo \"SUBMIT FAILED $name\""
    done; done; done
} > $LIST
echo "$(grep -c '^runai' $LIST) submit commands in ${LIST#$S/}; the first:"
head -n 1 $LIST
[ "$DRY" != 1 ] || exit 0
remote "mkdir -p $R/stage326/logs $R/stage326/banks $R/stage326/bundles"
scp -q -o BatchMode=yes $(for k in $REG; do echo $S/banks/manifest_${TAG}_g$k.json; done) "$HOST:$R/stage326/banks/"
for f in job326.sh codes326.py; do scp -q -o BatchMode=yes $S/$f "$HOST:$R/stage326/$f"; done
there=$(remote "cd $R/stage326/banks && sha256sum $(for k in $REG; do printf '%s ' manifest_${TAG}_g$k.json; done)" | awk '{print $1}')
[ "$kept" = "$there" ] || refuse "the manifests were not copied whole"
for f in job326.sh codes326.py; do same $S/$f $R/stage326/$f; done
echo "$(date '+%F %T') the manifests, job326.sh and codes326.py are copied; submitting"
remote "bash -s" < $LIST
jobs=$(remote "runai training standard list --project nglazman 2>&1") || true
echo "$(date '+%F %T') submitted; the list shows $(grep -cE "$JOB-$ANY-" <<< "$jobs") of $(grep -c '^runai' $LIST)"
