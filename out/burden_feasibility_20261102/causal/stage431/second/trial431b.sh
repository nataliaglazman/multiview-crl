#!/bin/bash
# Stage 431's scoring on made-up people, step by step as the job runs it; then spoilt inputs.   bash trial431b.sh WORK
S=$(cd "$(dirname "$0")" && pwd); export C=$S/../.. PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1; [ ! -e "$W" ] || { echo "$W exists"; exit 1; }; mkdir -p "$W"
. "$C/stage425/env425.sh"; export PYTHONPATH=$S:$C/stage406:$C/stage400:$PYTHONPATH S425_STUDIES=3 PYTHONUNBUFFERED=1
run() { "$PY" "$S/$1" "${@:2}" 2>&1 | tail -n "${LINES_:-1}" | cut -c1-260; }
for w in leads same; do
    A=$W/$w/adni O=$W/$w/adni/stage431; run world431.py $A $O $w
    for c in read bias result; do run score431.py $c $O --adni $A --jobs 5; done
    head -7 $O/rule.txt | cut -c1-220; LINES_=9 run recount431.py $O $A; head -3 $O/measures.csv; grep -c , $O/measures.csv
done
grep "^together\|^penalty\|^less bias\|^codes with" $W/leads/adni/stage431/rule.txt
A=$W/leads/adni O=$W/leads/adni/stage431
"$PY" - $O <<'P'
import sys, json, numpy as np
f = sys.argv[1] + "/draws.npz"; d = dict(np.load(f)); d["p8_c"][1, 0] += 1e-3; np.savez(f, **d)
P
echo "SPOILT a saved reading: $(run recount431.py $O $A)"
"$PY" - $A/stage425/parts/c1.npz <<'P'
import sys, numpy as np
f = sys.argv[1]; d = dict(np.load(f)); d["all"][5, 5] += 2e-6; np.savez(f, **d)
P
echo "SPOILT stage 425's reading: $(run score431.py read $O --adni $A --jobs 5)"
"$PY" - $O/layers/a1.npz <<'P'
import sys, numpy as np
f = sys.argv[1]; d = dict(np.load(f)); d["rows"] = d["rows"][::-1]; np.savez(f, **d)
P
rm $O/parts/p8_a1.npz
echo "SPOILT order: $("$PY" -c "
import score431 as M; from pathlib import Path
M.read(Path('$O'), Path('$A'), 'p8_a1')" 2>&1 | tail -1)"
echo TRIAL DONE
