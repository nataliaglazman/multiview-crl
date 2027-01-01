#!/bin/bash
# Both job scripts themselves in a made-up checkout.   bash rehearse465.sh WORK WORLD   (X=folder "export" of test_export465.py; EXPORT=0 skips the export; BIAS=0: no bias; SPOIL=1: spoilt runs too)
set -uo pipefail
H0=$(cd "$(dirname "$0")" && pwd); C=$(cd "$H0/.." && pwd); ROOT=$(cd "$C/../../.." && pwd); W=$1 WORLD=$2 D=out/burden_feasibility_20261102
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
. "$H0/env465.sh"
M=$W/checkout; R=$M/$D; mkdir -p "$W/bin"; cp -rs /data/natalia/stage406_trial/read/checkout "$M" || exit 1
for x in adni stage425 stage431c stage465 stage460; do rm -rf "${R:?}/$x"; done; mkdir -p "$R"/{adni,stage431c,stage465,stage460}; ln -s "$C/stage425" "$R/stage425"
for x in stage371/all371.py stage304/quick/bias304.py stage384/export384.py stage400/export400.py stage406/export406.py stage313/warm.py stage367/one367.py stage330/window330.py stage330/maps330.npz; do mkdir -p "$R/$(dirname $x)"; cp --remove-destination "$C/$x" "$R/$x"; done
for x in 256 252 235 225 223 221 218 214 213 212 190 179 156 90; do [ -e "$R/stage$x" ] || ln -s "$C/stage$x" "$R/stage$x"; done
cp "$C/stage431/third/score431.py" "$R/stage431c/"; cp "$C"/stage460/{score460,nets460}.py "$R/stage460/"; cp "$H0"/{NOTES.md,netlist.py,job_export465.sh,job_score465.sh,export463.py,export465.py,score465.py,recount465.py} "$R/stage465/"
[ -e "$R/reference" ] || ln -s "$C/../reference" "$R/reference"
printf '#!/bin/bash\nexec %s "$@"\n' "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
A=$R/adni O=$R/adni/stage465 E=$R/stage465/job_export465.sh J=$R/stage465/job_score465.sh
marks() { "$PY" - "$1" "$A" <<'P'
import hashlib, os, sys
from pathlib import Path
j, a = Path(sys.argv[1]), sys.argv[2]
L = j.read_text().splitlines()
for i, x in enumerate(L):
    if x.startswith("check $A/"):
        p = x.split()[1]; f = Path(p.replace("$A", a))
        L[i] = f"check {p} {hashlib.sha256(f.read_bytes()).hexdigest()[:12] if f.exists() else '0' * 12}"
if os.environ.get("BIAS") == "0":  # no bias saved in the made-up world, and none counted
    L = [x for x in L if "/bias/" not in x and not x.startswith(("step bias", "clean \"$O\"/bias", "agrees recount_bias")) and '" bias >' not in x]
j.write_text("\n".join(L).replace("--jobs 12", "--jobs 3").replace("--jobs 8", "--jobs 2").replace("readings 6", "readings 2") + "\n")
P
}
job() { (unset PYTHONPATH; export PATH=$W/bin:$PATH; bash "$@" 2>&1 | cut -c1-330); }
if [ "${EXPORT:-1}" = 1 ]; then
    echo "== the export job"; cp -r "$X/adni/." "$A/"; echo '{"made": "up"}' > "$A/bank_n4_96/bank_meta.json"
    marks "$E"; job "$E"; grep -c "^saved" "$O/logs/export.log"; tail -n 2 "$O/logs/export.log" | cut -c1-200
    echo "AGAIN: $(job "$E" | tail -n 1); networks made again: $(grep -c '^saved' "$O/logs/export.log")"
    rm "$O/layers/q1.npz"; echo "ONE GONE: $(job "$E" | tail -n 1); made again: $(grep -c '^saved' "$O/logs/export.log")"
    cp "$R/stage465/netlist.py" "$W/n.py"; echo "# x" >> "$R/stage465/netlist.py"; echo "CHANGED LIST: $(job "$E" | tail -n 1)"; cp "$W/n.py" "$R/stage465/netlist.py"
fi
echo "== the scoring job, world $WORLD"
rm -rf "$A/stage425" "$A/stage460" "$A/stage431" "$O"; mkdir -p "$O"; S425_STUDIES=3 "$PY" "$H0/world465.py" "$A" "$O" "$WORLD" | tail -n 1; marks "$J"
[ "${SPOIL:-0}" = 1 ] && echo "SETTING ON: $(S425_STUDIES=3 job "$J" | tail -n 1)"
sed -i '/S425_STUDIES/d' "$J"; export S425_STUDIES=3
SECONDS=0; job "$J"; echo "$SECONDS s"; ls "$O"
head -n 4 "$O/rule.txt" | cut -c1-300; wc -l "$O/rule.txt" "$O/measures.csv"; head -n 1 "$O/measures.csv"; [ "${BIAS:-1}" = 0 ] || head -n 3 "$O/bias.txt" | cut -c1-200
if [ "${SPOIL:-0}" = 1 ]; then
    spoil() { "$PY" - "$1" "$2" <<'P'
import sys, numpy as np
f = sys.argv[1]; d = dict(np.load(f)); exec(sys.argv[2]); np.savez(f, **d)
P
    }
    keep() { cp "$1" "$W/kept"; }; back() { cp "$W/kept" "$1"; }; P=$O/parts
    rm "$P/p8_t42.npz" "$O/bias/p8_t42.npz"; echo "RESTART: $(job "$J" | tail -n 1); read again $(grep -c '^READ [a-z0-9]*_' "$O/logs/read.log"), bias again $(grep -c '^BIAS [a-z]' "$O/logs/bias.log")"
    keep "$P/p8_t42.npz"; spoil "$P/p8_t42.npz" "d['all'][0] += 1e-3; d['kept_all'][0] += 1e-3"; echo "A READING .001 OFF: $(job "$J" | tail -n 1)"; back "$P/p8_t42.npz"
    keep "$P/p8_u42_other.npz"; spoil "$P/p8_u42_other.npz" "d['all'][0] += .1; d['kept_all'][0] += .1"; job "$J" > /dev/null; echo "EXCHANGED PEOPLE READ SOMETHING: $(sed -n 2p "$O/rule.txt" | cut -c1-170)"; back "$P/p8_u42_other.npz"
    keep "$P/one_a1.npz"; spoil "$P/one_a1.npz" "d['all'][0] += 2e-3"; echo "A 1 MM READING .002 OFF: $(job "$J" | tail -n 1)"; back "$P/one_a1.npz"
    keep "$O/again460/parts/u2.npz"; spoil "$O/again460/parts/u2.npz" "d['all'][0] += 2e-3"; echo "A CODE READING .002 OFF: $(job "$J" | tail -n 1)"; back "$O/again460/parts/u2.npz"
    keep "$P/p8_t42.npz"; spoil "$P/p8_t42.npz" "d['checks'][0] = -1e-3"; rm -f "$O"/bias/*.npz; echo "THE LEFT-OUT FORMULA FAILS: $(job "$J" | tail -n 1)"; head -n 2 "$O/rule.txt" | cut -c1-230; head -n 1 "$O/bias.txt"; ls "$O/bias" | wc -l; back "$P/p8_t42.npz"
    keep "$O/layers/t42.npz"; spoil "$O/layers/t42.npz" "d['rows'] = d['rows'][::-1]"; rm "$P/p8_t42.npz"; echo "LAYER OF OTHER PEOPLE: $(job "$J" | tail -n 1)"; back "$O/layers/t42.npz"
    echo x >> "$R/stage465/NOTES.md"; echo "CHANGED RULES: $(job "$J" | tail -n 1) / $(job "$E" | tail -n 1)"
fi
echo REHEARSAL DONE
