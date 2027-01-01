#!/bin/bash
# Stage 331, the picture: rehearsal of job_links331.sh on made-up people, in the folder where rehearse_s331.sh has finished. Only the checksums of the made-up files,
# the processes and the threads differ from the real job.   bash rehearse_links331.sh ROOT PYTHON [PROCS]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$1 REAL=$2 PROCS=${3:-5}; cd "$ROOT"
D=out/burden_feasibility_20261102; export REAL ROOT; W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
rm -rf "$D/adni/stage331/links"; cp "$HERE/links331.py" $D/stage331/
make() {
    while IFS= read -r line; do
        case "$line" in
            'check $A/stage115/'*) echo "$line" ;;
            'check $A/'* | 'check $D/stage331/'*) f=$(awk '{print $2}' <<< "$line"); p=${f/\$A/$D/adni} p=${p/\$D/$D}; echo "check $f $(sha256sum "$p" | cut -c1-12)" ;;
            *) echo "$line" ;;
        esac
    done < "$HERE/job_links331.sh" | sed -e "s/xargs -P 10/xargs -P $PROCS/" -e 's/THREADS=2/THREADS=1/g' > $D/stage331/job_links331.sh
}
make; echo "$(diff "$HERE/job_links331.sh" $D/stage331/job_links331.sh | grep '^>' | grep -v -c '^> check') lines besides checksums differ from the real job"
mkdir "$W/bin"; cat > "$W/bin/python" <<'PY'
#!/bin/bash
[ "$1" = - ] && exec "$REAL" "$@"
PYTHONPATH=$PYTHONPATH:$ROOT/worlds exec "$REAL" "$ROOT/worlds/world331.py" driver "$@"
PY
chmod +x "$W/bin/python"; export PATH=$W/bin:$PATH; unset PYTHONPATH
run() { bash $D/stage331/job_links331.sh > "$W/log.txt" 2>&1 || { echo "the job did not exit 0"; exit 1; }; tail -n "${1:-1}" "$W/log.txt" | cut -c1-230; }
echo "1. a changed code file:"; f=$D/adni/stage305/joined/R512_s1.npz; cp $f "$W/keep"; echo x >> $f; run; mv "$W/keep" $f; [ ! -e $D/adni/stage331/links ] || { echo "it wrote something"; exit 1; }
echo "2. the whole job:"; time run 200; tail -n 1 "$W/log.txt" | grep -q "LINKS DONE"
echo "3. started again with one part missing:"; cp $D/adni/stage331/links/links.npz "$W/links.npz"; rm $D/adni/stage331/links/parts/T1_E.npz; run
"$REAL" - "$W/links.npz" $D/adni/stage331/links/links.npz <<'PY'
import sys, numpy as np
a, b = (np.load(f) for f in sys.argv[1:]); assert a.files == b.files and all(np.array_equal(a[k], b[k]) for k in a.files); print("the same links;", {k: a[k].shape for k in a.files})
PY
echo "4. a saved score that these graphs do not give:"; r=$D/adni/stage331/result.json; cp $r "$W/result.json"
"$REAL" - $r <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); d["study"]["A"][1][7] += .1; json.dump(d, open(sys.argv[1], "w"))
PY
make; run; cp "$W/result.json" $r; make
echo "5. the check on the PC's side:"; PYTHONPATH=$D/stage331:. "$REAL" $D/stage331/links331.py check $D/adni/stage331/links/links.npz --result $r
echo REHEARSAL DONE
