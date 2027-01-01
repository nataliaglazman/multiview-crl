"""Stage 339: writes job_s339.sh: the checks of stage 328's and stage 331's jobs (the same helper files and tables), this stage's files, and the parts."""
import hashlib
import re
from pathlib import Path

H = Path(__file__).resolve().parent
sha = lambda f: hashlib.sha256((H.parent / f).read_bytes()).hexdigest()[:12]
old = {}
for f in ("stage328/job_s328.sh", "stage331/job_s331.sh"):
    for x in (H.parent / f).read_text().splitlines():
        m = re.fullmatch(r"check (\S+) (\S{12})", x)
        if m:
            assert old.setdefault(m[1], m[2]) == m[2], m[1]
old["$D/stage339/one339.py"] = sha("stage339/one339.py")
for f in ("stage328/pairs328.py", "stage328/codes328.json", "stage328/sets328.json", "stage331/graph331.py", "stage331/pc331.py"):
    assert old[f"$D/{f}"] == sha(f), f
checks = "\n".join(f"check {k} {v}" for k, v in sorted(old.items()))
modules = {"one339": "stage339", "pairs328": "stage328", "graph331": "stage331", "pc331": "stage331", "codes323": "stage323", "ways323": "stage323", "check318": "stage318", "bias304": "quick", "both304": "quick", "core281": "stage281"}
(H / "job_s339.sh").write_text(f"""#!/bin/bash
# Stage 339 (rules: causal/stage339/NOTES.md): bias and causal graphs at 1 mm. One CPU job, nothing trained; written by make_job.py. Writes adni/stage339/: group results
# only; it refuses to finish if an output holds a subject ID. Always exits 0, because a non-zero exit makes Run:ai start the pod again; the last line says how it
# ended. A pod that is started again keeps the parts that are done.
#   bash out/burden_feasibility_20261102/stage339/job_s339.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage339
export T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
stop() {{ echo "$(date '+%F %T') ONE-MM TEST FAILED: $*"; exit 0; }}
check() {{ # FILE SHA
    [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"
}}
{checks}
export PYTHONPATH=$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 THREADS=2 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
echo "$(date '+%F %T') stage 339 one-mm test on $(hostname)"
python - <<'END' || stop "a module comes from another place"
import importlib

for m, d in {modules!r}.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
python "$D/stage339/one339.py" files --adni "$A" || stop "a code file is not the named one"
mkdir -p "$O/logs" "$O/parts"
one() {{ # TEST CODE HOW CHUNK: written whole or not at all; kept if it is there
    f=$1_$2_$3_${{4/\\//of}}
    [ -s "$O/parts/$f.npz" ] && return 0
    python "$D/stage339/one339.py" "$1" "$T/$f.npz" --kind "$2" --how "$3" --chunk "$4" \\
        --measures "$D/stage304/quick/measures.json" --adni "$A" --bank2 "$A/bank_n4_96" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \\
        --manifest "$A/bank_n4_64/manifest.csv" --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv" --plasma "$A/stage115/upenn_plasma.csv" \\
        --mmse "$A/stage115/mmse.csv" --tables146 "$A/stage146/tables" --tables173 "$A/stage173/tables" --ashs "$A/stage208/tables/ADNI_PICSLASHS_14Dec2026.csv" \\
        > "$O/logs/$f.log" 2>&1 && cp "$T/$f.npz" "$O/parts/.$f.$(hostname)" && mv "$O/parts/.$f.$(hostname)" "$O/parts/$f.npz"
}}
export -f one
parts() {{ python "$D/stage339/one339.py" list; }} # TEST CODE HOW CHUNK
[ "$(parts | wc -l)" = 68 ] || stop "the list of parts"
parts | xargs -P 14 -L 1 bash -c 'one "$@"' _ || stop "a part failed: $(tail -q -n 1 "$O"/logs/*.log | grep -v '^PART' | head -n 2 | cut -c1-160 | tr '\\n' ' ')"
echo "$(date '+%F %T') every part is done"
python "$D/stage339/one339.py" join "$O/result.json" --parts "$O/parts" --measures "$D/stage304/quick/measures.json" --adni "$A" \\
    > "$O/logs/join.log" 2>&1 || stop "join: $(tail -n 1 "$O/logs/join.log" | cut -c1-200)"
n=$(cat "$O/result.json" "$O"/logs/*.log | grep -a -c -E '[0-9]{{3}}_S_[0-9]{{3,5}}' || true)
[ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
python "$D/stage339/one339.py" rule "$O/result.json" --out "$O/rule.txt" || stop "rule"
echo "$(date '+%F %T') ONE-MM TEST DONE"
""")
print("job_s339.sh:", len(old), "files checked")
