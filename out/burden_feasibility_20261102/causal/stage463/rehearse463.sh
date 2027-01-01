#!/bin/bash
# Both job scripts of a stage themselves in a made-up checkout.   bash rehearse463.sh STAGEFOLDER WORK WORLD   (X=folder "export" of test_export463.py; EXPORT=0 skips the export; BIAS=0: readings, rule and second program only; SPOIL=1: spoilt runs too)
set -uo pipefail
H0=$(cd "$1" && pwd); C=$(cd "$H0/.." && pwd); ROOT=$(cd "$C/../../.." && pwd); W=$2 WORLD=$3 D=out/burden_feasibility_20261102; HERE=$H0
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
. "$C/stage463/env463.sh"; n=$(cd "$H0" && "$PY" -c 'import netlist as N; print(N.STAGE)'); P463=$C/stage463
M=$W/checkout; R=$M/$D; mkdir -p "$W/bin"; cp -rs /data/natalia/stage406_trial/read/checkout "$M" || exit 1
rm -rf "$R/adni" "$R/stage425" "$R/stage431c" "$R/stage$n"; mkdir -p "$R/adni" "$R/stage431c" "$R/stage$n"; ln -s "$C/stage425" "$R/stage425"
for f in stage371/all371.py stage304/quick/bias304.py stage384/export384.py; do mkdir -p "$R/$(dirname $f)"; cp --remove-destination "$C/$f" "$R/$f"; done
cp "$C/stage431/third/score431.py" "$R/stage431c/"; cp "$H0"/{NOTES.md,netlist.py,job_export$n.sh,job_score$n.sh} "$P463"/{export463.py,score463.py,recount463.py} "$R/stage$n/"
printf '#!/bin/bash\nexec %s "$@"\n' "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
A=$R/adni O=$R/adni/stage$n E=$R/stage$n/job_export$n.sh J=$R/stage$n/job_score$n.sh
marks() { "$PY" - "$1" "$A" <<'P'
import hashlib, sys
from pathlib import Path
j, a = Path(sys.argv[1]), sys.argv[2]
L = j.read_text().splitlines()
for i, x in enumerate(L):
    if x.startswith("check $A/"):
        p = x.split()[1]; f = Path(p.replace("$A", a))
        L[i] = f"check {p} {hashlib.sha256(f.read_bytes()).hexdigest()[:12] if f.exists() else '0' * 12}"
import os
if os.environ.get("BIAS") == "0":  # no bias saved in the made-up world, and none counted
    L = [x for x in L if "/bias/" not in x and not x.startswith(("step bias", "clean \"$O\"/bias", "agrees recount_bias")) and '" bias >' not in x]
j.write_text("\n".join(L).replace("--jobs 12", "--jobs 5").replace("--jobs 8", "--jobs 3").replace("--jobs 3 9", "").replace("readings 6", "readings 3") + "\n")
P
}
job() { (unset PYTHONPATH; export PATH=$W/bin:$PATH; bash "$@" 2>&1 | cut -c1-330); }
if [ "${EXPORT:-1}" = 1 ]; then
    echo "== the export job"; cp -r "$X/adni/." "$A/"; for d in $(find "$A" -name test_ids.npy -printf '%h\n'); do echo '{"made": "up"}' > "$d/bank_meta.json"; done
    marks "$E"; job "$E"; grep -c "^saved" "$O/logs/export.log"; tail -n 2 "$O/logs/export.log" | cut -c1-200
    echo "AGAIN: $(job "$E" | tail -n 1); networks made again: $(grep -c '^saved' "$O/logs/export.log")"
    f=$(find "$O/codes" -name '*.npz' | sort | head -1); mv "$f" "$W/gone.npz"; cp "$R/stage$n/netlist.py" "$W/n.py"; echo "# x" >> "$R/stage$n/netlist.py"
    echo "CHANGED LIST OF NETWORKS: $(job "$E" | tail -n 1)"; cp "$W/n.py" "$R/stage$n/netlist.py"; echo "ONE CODE GONE: $(job "$E" | tail -n 1); made again: $(grep -c '^saved' "$O/logs/export.log")"
fi
echo "== the scoring job, world $WORLD"
rm -rf "$A/stage425" "$A/stage460" "$O"; mkdir -p "$O"; (cd "$H0" && S425_STUDIES=3 "$PY" "$P463/world463.py" "$A" "$O" "$WORLD") | tail -n 1; marks "$J"
[ "${SPOIL:-0}" = 1 ] && echo "SETTING ON: $(S425_STUDIES=3 job "$J" | tail -n 1)"
sed -i '/S425_STUDIES/d' "$J"; export S425_STUDIES=3
SECONDS=0; job "$J"; echo "$SECONDS s"; ls "$O"
head -n $(($(grep -c '^question\|^2 mm\|^1 mm' "$O/rule.txt") + 3)) "$O/rule.txt" | cut -c1-260; [ "${BIAS:-1}" = 0 ] || { head -n 5 "$O/bias.txt"; tail -n 1 "$O/bias.txt"; }; tail -n 5 "$O/logs/recount.log" | cut -c1-260
grep "^differences, copies apart" "$O/rule.txt" | cut -c1-160
if [ "${SPOIL:-0}" = 1 ]; then
    spoil() { "$PY" - "$1" "$2" <<'P'
import sys, numpy as np
f = sys.argv[1]; d = dict(np.load(f)); exec(sys.argv[2]); np.savez(f, **d)
P
    }
    keep() { cp "$1" "$W/kept"; }; back() { cp "$W/kept" "$1"; }; new=$(cd "$H0" && "$PY" -c 'import netlist as N; print(next(iter(N.NET)), N.OTHERS[0], next(f"{k}{N.COPIES[k][1]}" for k in N.SAVED))'); read -r one other known <<< "$new"
    rm "$O/parts/$one.npz" "$O/bias/$one.npz"; echo "RESTART: $(job "$J" | tail -n 1); read again $(grep -c '^READ [a-z][a-z0-9_]' "$O/logs/read.log"), bias again $(grep -c '^BIAS [a-z]' "$O/logs/bias.log")"
    keep "$O/parts/$one.npz"; spoil "$O/parts/$one.npz" "d['all'][0] += 1e-3; d['kept_all'][0] += 1e-3"; echo "A READING .001 OFF: $(job "$J" | tail -n 1)"; back "$O/parts/$one.npz"
    keep "$O/parts/$one.npz"; spoil "$O/parts/$one.npz" "d['met'] = 'other draws'"; echo "OTHER DRAWS: $(job "$J" | tail -n 1)"; back "$O/parts/$one.npz"
    keep "$O/parts/$other.npz"; spoil "$O/parts/$other.npz" "d['all'][0] += .1; d['kept_all'][0] += .1"; job "$J" > /dev/null; echo "EXCHANGED PEOPLE READ SOMETHING: $(sed -n 2p "$O/rule.txt" | cut -c1-150)"; back "$O/parts/$other.npz"
    keep "$O/parts/$known.npz"; spoil "$O/parts/$known.npz" "d['all'][0] += 2e-3"; echo "A SAVED READING .002 OFF: $(job "$J" | tail -n 1)"; back "$O/parts/$known.npz"
    rm -f "$O"/bias/*.npz; keep "$O/parts/$one.npz"; spoil "$O/parts/$one.npz" "d['checks'][0] = -1e-3"; echo "THE LEFT-OUT FORMULA FAILS: $(job "$J" | tail -n 1)"; head -n 2 "$O/rule.txt" | cut -c1-230; head -n 1 "$O/bias.txt"; tail -n 1 "$O/bias.txt"; back "$O/parts/$one.npz"
    keep "$O/codes/$one.npz"; spoil "$O/codes/$one.npz" "d['rows'] = d['rows'][::-1]"; rm "$O/parts/$one.npz"; echo "CODE OF OTHER PEOPLE: $(job "$J" | tail -n 1)"; back "$O/codes/$one.npz"
    echo x >> "$R/stage$n/NOTES.md"; echo "CHANGED RULES: $(job "$J" | tail -n 1) / $(job "$E" | tail -n 1)"
fi
echo REHEARSAL DONE
