#!/bin/bash
# Stage 362: copies the program and the job to the cluster, submits ONE CPU job (the user's yes is in NOTES.md) and brings the group results back. On the lab PC.   submit362.sh [go]
set -euo pipefail
cd "$(dirname "$0")"
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
R=$REPO/$D NAME=burden-s362-graphs
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
refuse() { echo "REFUSED: $*"; exit 1; }
sha() { sha256sum "$1" | cut -c1-12; }
grep -q '^check .D/stage362/graph362.py '"$(sha graph362.py)"'$' job362.sh || refuse "the job names another program"
bash -n job362.sh || refuse "job362.sh does not parse"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai does not answer: $(tail -n 1 <<< "$jobs")"
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then refuse "runai is not logged in"; fi
if grep -q "$NAME" <<< "$jobs"; then refuse "a job called $NAME exists"; fi
while read -r f h; do [ "$(remote "sha256sum $R/$f" < /dev/null | cut -c1-12)" = "$h" ] || refuse "$f on the cluster is not the checked $h"; done < <(grep -oE '^check \$[AD]/[^ ]+ [0-9a-f]{12}$' job362.sh | grep -v stage362 | sed -E 's/^check \$A\//adni\//; s/^check \$D\///')
echo "every input is there and as checked"
submit="runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --exclude-node h1 --exclude-node h2 --exclude-node h3 \
--backoff-limit 20 --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G --host-path path=/nfs,mount=/nfs,readwrite \
--command -- bash -c \"cd $REPO && bash $D/stage362/job362.sh >> $D/adni/logs/stage362.log 2>&1\""
[ "${1:-}" = go ] || { echo "DRY RUN: nothing copied or submitted"; exit 0; }
remote "mkdir -p $R/stage362 $R/adni/logs"
for f in graph362.py job362.sh; do
    remote "cat > $R/stage362/$f" < "$f"
    [ "$(remote "sha256sum $R/stage362/$f" < /dev/null | cut -c1-12)" = "$(sha "$f")" ] || refuse "$f was not copied whole"
done
remote "$submit" < /dev/null
echo "$(date '+%F %T') submitted $NAME"
setsid nohup bash wait362.sh > wait.log 2>&1 < /dev/null &
