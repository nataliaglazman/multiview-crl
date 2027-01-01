#!/bin/bash
# Stage 479's scoring job once more in a finished made-up checkout, with one thing spoilt at a time: it has to stop.   bash trial479_spoil.sh WORK      WORK: made by trial479_score.sh
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) C=$(cd "$(dirname "$0")/.." && pwd) W=$1 D=out/burden_feasibility_20261102
HERE=$S; . "$C/stage463/env463.sh"; echo 600 > /proc/self/oom_score_adj
R=$W/checkout/$D; A=$R/adni O=$R/adni/stage479 J=$R/stage479/job_score479.sh; export S425_STUDIES=3
job() { (unset PYTHONPATH; export PATH=$W/bin:$PATH S479_TRIAL=1 S479_SIDE=6; bash "$J" 2>&1 | tail -n 1 | cut -c1-260); }
py() { "$PY" -c "import sys, numpy as np; f = sys.argv[1]; d = dict(np.load(f)); exec(sys.argv[2]); np.savez(f, **d)" "$@"; }
keep() { cp "$1" "$W/kept"; }; back() { cp --remove-destination "$W/kept" "$1"; }
rm -f "$O/DONE_score"
echo "AN INPUT CHANGED: $(f=$A/stage460/parts/p42.npz; keep $f; py $f "d['all'][0] += .002"; job; back $f)"
echo "A FROZEN FILE CHANGED: $(f=$R/stage479/netlist.py; keep $f; echo '# x' >> $f; job; back $f)"
f=$A/stage460/parts/p42.npz; keep $f; py $f "d['all'][0] += .002"; cp "$R/stage479/inputs479.sha256" "$W/i"; cp "$R/stage479/frozen.sha256" "$W/z"
(cd "$A" && sha256sum stage460/{codes,parts}/*.npz stage460/bias/*.npz stage425/people.npz) > "$R/stage479/inputs479.sha256"; (cd "$R/stage479" && sha256sum $(awk '{print $2}' frozen.sha256) > z && mv z frozen.sha256)
echo "A SAVED READING .002 OFF: $(job)"; back $f; cp "$W/i" "$R/stage479/inputs479.sha256"; cp "$W/z" "$R/stage479/frozen.sha256"
f=$O/changes/n1.npz; [ -e "$f" ] || f=$(ls "$O"/changes/*.npz | head -1); keep "$f"; "$PY" -c "import sys, numpy as np; d = dict(np.load(sys.argv[1])); print({k: v.shape for k, v in d.items()})" "$f" | cut -c1-300
k=$("$PY" -c "import sys, numpy as np; d = np.load(sys.argv[1]); print(next(k for k in d.files if d[k].dtype.kind == 'f' and d[k].ndim >= 1))" "$f"); py "$f" "d['$k'] = d['$k'] + .01"; echo "A READ CHANGE .01 OFF ($k): $(job)"; back "$f"
echo SPOIL DONE
