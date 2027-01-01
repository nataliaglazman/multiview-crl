#!/bin/bash
# Stage 331: rehearsal of the job itself with made-up people in place of ADNI (world331.py). Works in ROOT, a folder laid out as on the cluster (code files at the
# places that the job names). Only these differ from the real job: the checksums of the made-up data files, fewer studies and subsets, gate 3's bar (170
# made-up people with overlapping measures cannot reach .80), processes and threads.
#   bash rehearse_s331.sh ROOT PYTHON [PROCS]
set -euo pipefail
ROOT=$1 REAL=$2 PROCS=${3:-8}
cd "$ROOT"
D=out/burden_feasibility_20261102
export REAL ROOT; W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
for f in stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv; do mkdir -p "$D/adni/$(dirname $f)"; echo made-up > "$D/adni/$f"; done
sed -i.bak -e 's/STUDIES, SUBSETS, KEEP = 400, 400, 0.8/STUDIES, SUBSETS, KEEP = 100, 40, 0.8/' -e 's/PICKS, PICK_STUDIES = 200, 100/PICKS, PICK_STUDIES = 10, 20/' \
    -e 's/TOL, READABLE, FLOOR = 0.002, 0.80, 0.10/TOL, READABLE, FLOOR = 0.002, 0.60, 0.10/' $D/stage331/graph331.py
grep -q "= 100, 40, 0.8" $D/stage331/graph331.py && grep -q "= 10, 20" $D/stage331/graph331.py && grep -q "= 0.002, 0.60, 0.10" $D/stage331/graph331.py
while IFS= read -r line; do
    case "$line" in
        'check $A/stage115/'*) echo "$line" ;;
        'check $A/'* | 'check $D/stage331/'*) f=$(awk '{print $2}' <<< "$line"); p=${f/\$A/$D/adni} p=${p/\$D/$D}; echo "check $f $(sha256sum "$p" | cut -c1-12)" ;;
        *) echo "$line" ;;
    esac
done < $D/stage331/job_s331.sh | sed -e "s/xargs -P 14/xargs -P $PROCS/" -e "s/--procs 14/--procs $PROCS/" -e 's/THREADS=2/THREADS=1/g' > "$W/job.sh"
diff $D/stage331/job_s331.sh "$W/job.sh" | grep '^>' | sed 's/ [0-9a-f]\{12\}$//' | cut -c1-150 > "$W/changed.txt" || true
echo "$(wc -l < "$W/changed.txt") lines of the job differ from the real one"; mv "$W/job.sh" $D/stage331/job_s331.sh
mkdir "$W/bin"; cat > "$W/bin/python" <<'PY'
#!/bin/bash
[ "$1" = - ] && exec "$REAL" "$@"
PYTHONPATH=$PYTHONPATH:$ROOT/worlds exec "$REAL" "$ROOT/worlds/world331.py" driver "$@"
PY
chmod +x "$W/bin/python"; export PATH=$W/bin:$PATH
unset PYTHONPATH
run() { bash $D/stage331/job_s331.sh > "$W/log.txt" 2>&1 || { echo "the job did not exit 0"; exit 1; }; tail -n "${1:-1}" "$W/log.txt" | cut -c1-230; }
echo "1. a changed code file:"; f=$D/adni/stage305/joined/R512_s1.npz; cp $f "$W/keep"; echo x >> $f; run; mv "$W/keep" $f
[ ! -e $D/adni/stage331 ] || { echo "it wrote something"; exit 1; }
echo "2. the whole job:"; time run 200; tail -n 1 "$W/log.txt" | grep -q "GRAPH TEST DONE"
echo "3. started again with one part missing:"; cp $D/adni/stage331/rule.txt "$W/rule.txt"; rm $D/adni/stage331/parts/T1_E.npz; run; cmp "$W/rule.txt" $D/adni/stage331/rule.txt && echo "the same report"
echo "4. a subject ID in a log:"; echo "123_S_4567" >> $D/adni/stage331/logs/both_R.log; run; tail -n 1 "$W/log.txt" | grep -q "hold a subject ID (1 lines)"
echo "5. the check on the PC's side:"; PYTHONPATH=$D/stage331 "$REAL" $D/stage331/check331.py words $D/adni/stage331/result.json | tail -n 1
echo REHEARSAL DONE
