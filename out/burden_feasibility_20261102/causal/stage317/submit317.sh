#!/bin/bash
# Stage 317: puts the scorer and its job script on the cluster, checks every input is there, and submits the ONE CPU job the
# user approved on 22 Dec ("Run the test"). Without "go" it stops before copying or submitting anything (a dry run).
#   bash submit317.sh [go]
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
NAME=burden-s317-plain R=$REPO/$D
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
die() { echo "STOPPED: $*"; exit 1; }
[ "$(sha256sum "$S/plain317.py" | cut -c1-12)" = "$(grep -o 'plain317.py:[0-9a-f]*' "$S/job_plain.sh" | cut -d: -f2)" ] || die "job_plain.sh names another plain317.py"
# every input: the 21 networks at their stopping points, the regional code, the scans, the tables, the shared scripts
/home/ng24/miniconda3/envs/monai_env/bin/python - "$S" > /tmp/s317_inputs.$$ << 'EOF' || die "could not list the inputs"
import sys
from pathlib import Path
here = Path(sys.argv[1])
sys.path[:0] = [str(here), str(here.parent / "stage305"), str(here.parent / "stage288")]
import plain317 as Q
import score288 as W
stops = W.stops_of({f"{w}_{s}": __import__("json").loads((here.parent / ("stage272/curves/R_s%d.json" % s if w == 512 else f"stage288/curves/c{w}_s{s}.json")).read_text())["curve"]
                    for w in Q.WIDTHS for s in Q.SEEDS})
assert len(stops) == 21
for w in Q.WIDTHS:
    for s in Q.SEEDS:
        print(W.ckpt_export("adni", w, s, stops[f"{w}_{s}"]))
        print(W.curve_path("adni", w, s))
for s in Q.SEEDS:
    print(f"adni/stage305/joined/{Q.ER}_s{s}.npz")
for x in Q.SPLITS:
    print(f"adni/bank_n4_96/{x}_t1.npy\nadni/bank_n4_96/{x}_flair.npy\nadni/bank_n4_96/{x}_ids.npy")
print("adni/bank_n4_96/basis_t1.npz\nadni/bank_n4_96/basis_flair.npz\nadni/stage105/anchors.csv\nadni/stage138/freesurfer.csv\nadni/bank_n4_64/manifest.csv")
EOF
want=$(wc -l < /tmp/s317_inputs.$$)
have=$(remote "cd $R && while read -r f; do [ -s \"\$f\" ] && echo ok || echo \"missing \$f\"; done" < /tmp/s317_inputs.$$); rm -f /tmp/s317_inputs.$$
[ "$(grep -c '^ok$' <<< "$have")" = "$want" ] || die "$(grep '^missing' <<< "$have" | head -5)"
echo "all $want inputs are on the cluster"
for pair in $(grep -oE 'stage[0-9]+/[a-z_0-9]+\.(py|npz):[0-9a-f]{12}' "$S/job_plain.sh" | grep -v '^stage317/'); do
    [ "$(remote "sha256sum $R/${pair%%:*}" | cut -c1-12)" = "${pair##*:}" ] || die "${pair%%:*} on the cluster is not ${pair##*:}"
done
echo "the shared scripts and the region map there are the tested ones"
logs=$(remote "ls -d $R/adni/logs/stage317*.log $R/adni/stage317 $R/stage317 2> /dev/null")
[ -z "$logs" ] || die "stage 317 is already on the cluster: $logs"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || die "runai does not answer: $(tail -n 1 <<< "$jobs")"
case "$jobs" in *"$NAME"*) die "$NAME is already listed" ;; esac
cmd="cd $REPO && bash $D/stage317/job_plain.sh >> $D/adni/logs/stage317.log 2>&1"
submit="runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
--exclude-node h1 --exclude-node h2 --exclude-node h3 --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
--backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${1:-}" != go ]; then echo "DRY RUN, nothing copied or submitted. Would run:"; echo "$submit"; exit 0; fi
remote "mkdir -p $R/stage317" && scp -q -o BatchMode=yes "$S/plain317.py" "$S/job_plain.sh" "$HOST:$R/stage317/" || die "copy failed"
[ "$(remote "cd $R/stage317 && sha256sum plain317.py job_plain.sh" | awk '{print $1}')" = "$(cd "$S" && sha256sum plain317.py job_plain.sh | awk '{print $1}')" ] || die "the copies differ"
remote "$submit" && echo "$(date '+%F %T') submitted $NAME"
