#!/bin/bash
# Both job scripts themselves in a made-up checkout: the export on test_export460.py's made-up scans, the scoring on world460.py's made-up people.   bash rehearse460.sh WORK WORLD   (needs FOLDER of test_export460.py in $X)
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); C=$(cd "$S/.." && pwd); ROOT=$(cd "$C/../../.." && pwd); W=$1 WORLD=$2 X=${X:-/data/natalia/stage460_trial/export} D=out/burden_feasibility_20261102
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
. "$S/env460.sh"; OLD=/data/natalia/stage406_trial/read/checkout; M=$W/checkout; R=$M/$D; mkdir -p "$W/bin"; cp -rs "$OLD" "$M" || exit 1
rm -rf "$R/adni" "$R/stage425" "$R/stage431c" "$R/stage460"; mkdir -p "$R/adni" "$R/stage431c" "$R/stage460"; ln -s "$C/stage425" "$R/stage425"
for f in stage371/all371.py stage304/quick/bias304.py stage384/export384.py; do mkdir -p "$R/$(dirname $f)"; cp --remove-destination "$C/$f" "$R/$f"; done
cp "$C/stage431/third/score431.py" "$R/stage431c/"; cp "$S"/{NOTES.md,nets460.py,export460.py,score460.py,recount460.py,job_export460.sh,job_score460.sh} "$R/stage460/"
printf '#!/bin/bash\nexec %s "$@"\n' "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
A=$R/adni O=$R/adni/stage460 E=$R/stage460/job_export460.sh J=$R/stage460/job_score460.sh
marks() { # SCRIPT: the made-up files' own checksums in place of the cluster's
    "$PY" - "$1" "$A" <<'P'
import hashlib, sys
from pathlib import Path
j, a = Path(sys.argv[1]), sys.argv[2]
L = j.read_text().splitlines()
for i, x in enumerate(L):
    if x.startswith("check $A/"):
        p = x.split()[1]; f = Path(p.replace("$A", a))
        L[i] = f"check {p} {hashlib.sha256(f.read_bytes()).hexdigest()[:12]}" if f.exists() else f"check {p} 000000000000"
j.write_text("\n".join(L).replace("--jobs 12", "--jobs 4").replace("--jobs 9", "--jobs 2").replace("readings 6", "readings 3") + "\n")
P
}
job() { (unset PYTHONPATH; export PATH=$W/bin:$PATH; bash "$@" 2>&1 | cut -c1-330); }
echo "== the export job"
cp -r "$X/adni/." "$A/"; for e in 96 192; do echo '{"made": "up"}' > "$A/bank_n4_$e/bank_meta.json"; done
marks "$E"; job "$E"; grep -c "^saved" "$O/logs/export.log"; tail -n 2 "$O/logs/export.log" | cut -c1-200
echo "AGAIN: $(job "$E" | tail -n 1); networks made again: $(grep -c '^saved' "$O/logs/export.log")"
run=$A/runs/adni_n4_96_codebatch_predict0_own256w4_c512_20k_j1p5_aeenc_scanonly_s2; mv "$run" "$run.away"; mv "$O/codes/o2.npz" "$W/o2.npz"
echo "A NETWORK IS MISSING: $(job "$E" | tail -n 1)"; mv "$run.away" "$run"
cp "$R/stage460/nets460.py" "$W/n.py"; sed -i 's/own256w4_/own256w3_/' "$R/stage460/nets460.py"
echo "CHANGED LIST OF NETWORKS: $(job "$E" | tail -n 1)"; cp "$W/n.py" "$R/stage460/nets460.py"
f=$(ls "$A"/stage353/exports/*_s1_step40000.npz); cp "$f" "$W/k.npz"; cp "$(ls "$A"/stage353/exports/*_s2_step40000.npz)" "$f"
echo "CHANGED SAVED CODE: $(job "$E" | tail -n 1)"; cp "$W/k.npz" "$f"
echo "== the scoring job, world $WORLD"
rm -rf "$A/stage425" "$O"; mkdir -p "$O"; S425_STUDIES=${K:-3} "$PY" "$S/world460.py" "$A" "$O" "$WORLD" | tail -n 1; marks "$J"
echo "SETTING ON: $(S425_STUDIES=3 job "$J" | tail -n 1)"; sed -i '/S425_STUDIES/d' "$J"; export S425_STUDIES=${K:-3}
mv "$O/report.json" "$W/rep"; echo "NO REPORT: $(job "$J" | tail -n 1)"; mv "$W/rep" "$O/report.json"
SECONDS=0; job "$J"; echo "$SECONDS s"; ls "$O"
head -n 6 "$O/rule.txt" | cut -c1-260; head -n 4 "$O/bias.txt" | cut -c1-220; tail -n 5 "$O/logs/recount.log" | cut -c1-260; tail -n 3 "$O/logs/recount_bias.log" | cut -c1-200; head -n 2 "$O/measures.csv" | cut -c1-300; wc -l < "$O/measures.csv"
grep -ho "READ .*\|BIAS [a-z].*" "$O"/logs/{read,bias}.log | awk '{k=($2 ~ /_/)?"one scan or exchanged":$1" whole"; s[k]+=$(NF-1); c[k]++} END {for (k in s) print k, c[k], s[k]/c[k] " s each"}'
if [ "${SPOIL:-1}" = 1 ]; then
    rm "$O/parts/s1.npz" "$O/bias/u2.npz"; echo "RESTART: $(job "$J" | tail -n 1); read again $(grep -c '^READ [a-z][0-9_]' "$O/logs/read.log"), bias again $(grep -c '^BIAS [a-z]' "$O/logs/bias.log")"
    spoil() { "$PY" - "$1" "$2" <<'P'
import sys, numpy as np
f = sys.argv[1]; d = dict(np.load(f)); exec(sys.argv[2]); np.savez(f, **d)
P
    }
    keep() { cp "$1" "$W/kept"; }; back() { cp "$W/kept" "$1"; }
    keep "$O/parts/b1.npz"; spoil "$O/parts/b1.npz" "d['all'][0] += 1e-3; d['kept_all'][0] += 1e-3"; echo "A READING .001 OFF: $(job "$J" | tail -n 1)"; back "$O/parts/b1.npz"
    keep "$O/parts/o1.npz"; spoil "$O/parts/o1.npz" "d['met'] = 'other draws'"; echo "OTHER DRAWS: $(job "$J" | tail -n 1)"; back "$O/parts/o1.npz"
    keep "$O/parts/t42_other.npz"; spoil "$O/parts/t42_other.npz" "d['all'][0] += .1; d['kept_all'][0] += .1"; job "$J" > /dev/null; echo "EXCHANGED PEOPLE READ SOMETHING: $(sed -n 2p "$O/rule.txt" | cut -c1-150)"; back "$O/parts/t42_other.npz"
    keep "$O/parts/n1.npz"; spoil "$O/parts/n1.npz" "d['all'][0] += 2e-3"; echo "STAGE 425'S READING .002 OFF: $(job "$J" | tail -n 1)"; back "$O/parts/n1.npz"
    keep "$O/parts/u1.npz"; spoil "$O/parts/u1.npz" "d['checks'][0] = -1e-3"; rm -f "$O"/bias/*.npz; echo "THE LEFT-OUT FORMULA FAILS: $(job "$J" | tail -n 1)"; head -n 2 "$O/rule.txt" | cut -c1-230; head -n 1 "$O/bias.txt" | cut -c1-160; back "$O/parts/u1.npz"
    keep "$O/codes/q1.npz"; spoil "$O/codes/q1.npz" "d['rows'] = d['rows'][::-1]"; rm "$O/parts/q1.npz"; echo "CODE OF OTHER PEOPLE: $(job "$J" | tail -n 1)"; back "$O/codes/q1.npz"
    echo x >> "$R/stage460/NOTES.md"; echo "CHANGED RULES: $(job "$J" | tail -n 1) / $(job "$E" | tail -n 1)"
fi
echo REHEARSAL DONE
