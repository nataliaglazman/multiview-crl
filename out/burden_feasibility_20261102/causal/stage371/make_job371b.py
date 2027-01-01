"""Stage 371, Part B: writes job371b.sh from Part A's job (its checked files, paths and module check).   python make_job371b.py"""
import hashlib
from pathlib import Path

H = Path(__file__).resolve().parent
sha = lambda f: hashlib.sha256((H / f).read_bytes()).hexdigest()[:12]
old = (H / "job371.sh").read_text()
top, rest = old[old.index("set -uo pipefail"):].split("saved=$(", 1)
setup = rest[rest.index("export PYTHONPATH="):rest.index('python "$H/all371.py" twins')]
text = f'''#!/bin/bash
# Stage 371, PART B: question 1 with everything fitted again in 100 resamples of people, from saved codes. ONE CPU job, nothing trained; written
# by make_job371b.py. Writes adni/stage371b/. The checks run first, and no resample is run unless they pass. Always exits 0 (a non-zero exit makes Run:ai start the pod again); the last
# line says how it ended. A pod that is started again keeps the tasks that are done.
#   bash out/burden_feasibility_20261102/stage371/job371b.sh
{top}check $D/stage371/refit371.py {sha("refit371.py")}
check $D/stage371/rules371b.md {sha("rules371b.md")}
check $A/stage371/result.json {sha("out/result.json")}
{setup}one() {{ # TASK: written whole or not at all; kept if it is there
    [ -s "$O/parts/$1.npz" ] && return 0
    python "$H/refit371.py" task "$1" "$T/$1.npz" $FLAGS > "$O/logs/$1.log" 2>&1 && cp "$T/$1.npz" "$O/parts/.$1.$(hostname)" && mv "$O/parts/.$1.$(hostname)" "$O/parts/$1.npz" && rm "$T/$1.npz"
}}
export -f one
run() {{ python "$H/refit371.py" list "$1" | xargs -P "$2" -L 1 bash -c 'one "$@"' _ || stop "a task failed: $(tail -q -n 1 "$O"/logs/*.log | grep -v '^TASK\\|passes$' | head -n 2 | cut -c1-160 | tr '\\n' ' ')"; }}
run checks 9
python "$H/refit371.py" gate "$O/parts" --result "$A/stage371/result.json" --out "$O/checks.json" 2>&1 | tee "$O/logs/gate.log"
[ "${{PIPESTATUS[0]}}" = 0 ] || stop "a check fails; no resample was run"
echo "$(date '+%F %T') the checks pass"
run resamples 14
echo "$(date '+%F %T') every resample is done"
python "$H/refit371.py" join "$O/parts" --result "$A/stage371/result.json" --checks "$O/checks.json" --out "$O/partb.json" --text "$O/partb.txt" > "$O/logs/join.log" 2>&1 || stop "join: $(tail -n 1 "$O/logs/join.log" | cut -c1-200)"
n=$(cat "$O"/*.json "$O"/*.txt "$O"/logs/*.log | grep -a -c -E '[0-9]{{3}}_S_[0-9]{{3,5}}' || true)
[ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
cat "$O/partb.txt"
echo "$(date '+%F %T') PART B DONE"
'''.replace("O=$D/adni/stage371 ", "O=$D/adni/stage371b ").replace("ALL 253 FAILED", "PART B FAILED").replace('stage 371 on $(hostname)', 'stage 371, part B, on $(hostname)').replace("rules371.md\" | cut -c1-64","rules371b.md\" | cut -c1-64")
assert "stage371b" in text and "saved=" not in text and text.count("check $") > 60
(H / "job371b.sh").write_text(text)
print("job371b.sh written;", text.count("\ncheck "), "files checked")
