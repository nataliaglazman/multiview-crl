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
echo EXPORT HALF DONE
