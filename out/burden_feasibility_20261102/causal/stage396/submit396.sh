#!/bin/bash
# Run only with the user's explicit permission for one CPU job and its SSH file transfers.
set -euo pipefail
cd "$(dirname "$0")"
test "${1:-}" = APPROVED
test ! -e submitted.txt
name=burden-s396
repo=/nfs/home/nglazman/crl-2/multiview-crl
d=out/burden_feasibility_20261102
r=$repo/$d
host=aicheadnode
remote396() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$host" "$@"; }
sha256sum -c --quiet rules.sha256 inputs.sha256
remote396 "set -e; cd '$r'; test ! -e adni/logs/stage396.log; test ! -e adni/stage396; list=\$(runai training standard list --project nglazman); if grep -q '$name' <<< \"\$list\"; then exit 1; fi; mkdir stage396"
scp -qo BatchMode=yes RULES.md codes396.json measures371.json job396.sh score396.py references.txt inputs.sha256 "$host:$r/stage396/"
remote396 "cd '$r/stage396' && sha256sum -c inputs.sha256"
remote396 "cd '$r' && /usr/bin/python3 -" <<'PY'
from hashlib import sha256
from pathlib import Path
for line in Path("stage396/references.txt").read_text().splitlines():
    f,expected=line.split()
    if sha256(Path(f).read_bytes()).hexdigest()[:12]!=expected:
        raise SystemExit("changed "+f)
print("Reference checks passed")
PY
remote396 "cd $repo && runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --exclude-node h1 --exclude-node h2 --exclude-node h3 --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G --backoff-limit 0 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c 'cd $repo && bash $d/stage396/job396.sh > $d/adni/logs/stage396.log 2>&1'"
echo "$name" > submitted.txt
date -u
