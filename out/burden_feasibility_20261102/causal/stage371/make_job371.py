"""Stage 371: writes job371.sh from stage 344's job (its checked helper files) and this stage's own.   python make_job371.py SAVED   (first 12 of the sha256 of the saved parts, read in the job's order)"""
import hashlib
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
sha = lambda f: hashlib.sha256((H / f).read_bytes()).hexdigest()[:12]
old = (H.parent / "stage344/job_score344.sh").read_text()
keep = [x for x in old.splitlines() if x.startswith("check ") and not any(s in x for s in ("/stage175/", "/stage313/", "/stage315/", "/stage317/", "/stage323/parts", "/stage323c/", "/stage304/quick/result", "recount344", "/stage272/", "/stage305/joined"))]
own = [f"check $D/stage371/{f} {sha(f)}" for f in ("all371.py", "recount371.py", "measures371.json", "rules371.md")]
text = r'''#!/bin/bash
# Stage 371 (rules: causal/stage371/NOTES.md): bias left and reading over all 253 FreeSurfer measures, from saved codes. ONE CPU job, nothing trained; written by make_job371.py.
# Writes adni/stage371/: group results only; it refuses to finish if an output holds a subject ID. Always exits 0, because a non-zero exit makes Run:ai start the pod again; the last
# line says how it ended. A pod that is started again keeps the parts that are done. No comparison is computed unless every gate passes.
#   bash out/burden_feasibility_20261102/stage371/job371.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage371 H=$D/stage371
export T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
stop() { echo "$(date '+%F %T') ALL 253 FAILED: $*"; exit 0; }
check() { # FILE SHA
    [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"
}
@CHECKS@
saved=$(for k in stage344/parts/bias_Se stage353/parts/bias_T40 stage339/parts/bias_F16 stage328/parts/bias_R1 stage344/parts/bias_Qe stage344/parts/bias_R1e stage344/parts/bias_P1e stage350/parts/bias_E stage350/parts/bias_R stage350/parts/bias_W16 stage352/parts/bias_Ap; do for h in T1 FLAIR side; do for i in 0 1 2 3 4 5; do echo "$A/${k}_${h}_${i}of6.npz"; done; done; done; for i in 0 1 2 3 4 5; do echo "$A/stage323b/parts/best_both_image_${i}of6.npz"; done)
[ "$(cat $saved 2> /dev/null | sha256sum | cut -c1-12)" = "@SAVED@" ] || stop "the saved parts are not the checked ones"
export PYTHONPATH=$H:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 THREADS=2 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
echo "$(date '+%F %T') stage 371 on $(hostname); rules sha256 $(sha256sum "$H/rules371.md" | cut -c1-64)"
python - <<'END' || stop "a module comes from another place"
import importlib

for m, d in {'all371': 'stage371', 'fair344': 'stage344', 'one339': 'stage339', 'pairs328': 'stage328', 'codes323': 'stage323', 'ways323': 'stage323', 'check318': 'stage318', 'bias304': 'quick', 'both304': 'quick', 'core281': 'stage281', 'code_to_code': 'stage187'}.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
python "$H/all371.py" files --adni "$A" || stop "gate G1: a code file is not the named one"
mkdir -p "$O/logs" "$O/parts"
FLAGS="--adni $A --bank2 $A/bank_n4_96 --anchors $A/stage105/anchors.csv --freesurfer $A/stage138/freesurfer.csv --manifest $A/bank_n4_64/manifest.csv --demographics $A/stage112b/demographics.csv --apoe $A/stage112b/apoe.csv --plasma $A/stage115/upenn_plasma.csv --mmse $A/stage115/mmse.csv --tables146 $A/stage146/tables --tables173 $A/stage173/tables --ashs $A/stage208/tables/ADNI_PICSLASHS_14Dec2026.csv"
export FLAGS
python "$H/all371.py" twins "$T/folds.npy" "$T/twins.json" $FLAGS > "$O/logs/twins.log" 2>&1 || stop "twins: $(tail -n 1 "$O/logs/twins.log" | cut -c1-200)"
cat "$O/logs/twins.log"
one() { # TEST CODE HOW CHUNK: written whole or not at all; kept if it is there
    f=$1_$2_$3_$4
    [ -s "$O/parts/$f.npz" ] && return 0
    python "$H/all371.py" score "$T/$f.npz" --test "$1" --kind "$2" --how "$3" --chunk "$4" --folds "$T/folds.npy" $FLAGS > "$O/logs/$f.log" 2>&1 \
        && cp "$T/$f.npz" "$O/parts/.$f.$(hostname)" && mv "$O/parts/.$f.$(hostname)" "$O/parts/$f.npz" && rm "$T/$f.npz"
}
export -f one
parts() { python "$H/all371.py" list; } # TEST CODE HOW CHUNK
[ "$(parts | wc -l)" = 778 ] || stop "the list of parts"
parts | xargs -P 14 -L 1 bash -c 'one "$@"' _ || stop "a part failed: $(tail -q -n 1 "$O"/logs/*_*_*.log | grep -v '^PART' | head -n 2 | cut -c1-160 | tr '\n' ' ')"
echo "$(date '+%F %T') every part is done"
rm -f "$O/result.json"
python "$H/all371.py" join "$O/result.json" "$O/gates.json" --parts "$O/parts" --adni "$A" --twins "$T/twins.json" > "$O/logs/join.log" 2>&1 || stop "join: $(tail -n 1 "$O/logs/join.log" | cut -c1-200)"
n=$(cat "$O"/*.json "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
python "$H/all371.py" rule "$O/result.json" "$O/gates.json" --out "$O/rule.txt" || stop "a gate fails; no comparison was read"
python "$H/recount371.py" "$O/result.json" "$O/rule.txt" --parts "$O/parts" 2>&1 | tee "$O/logs/recount.log"
grep -q '^RECOUNT AGREES' "$O/logs/recount.log" || stop "the recount disagrees"
echo "$(date '+%F %T') ALL 253 DONE"
'''
text = text.replace("@CHECKS@", "\n".join(keep + own)).replace("@SAVED@", sys.argv[1])
(H / "job371.sh").write_text(text)
print("job371.sh:", len(keep) + len(own), "files checked")
