"""Stage 342: writes job_s342.sh from stage 339's job: the same checked helper files and tables, this stage's files, one run instead of the parts."""
import hashlib
import re
from pathlib import Path

H = Path(__file__).resolve().parent
sha = lambda f: hashlib.sha256((H.parent / f).read_bytes()).hexdigest()[:12]
old = (H.parent / "stage339/job_s339.sh").read_text()
checks = re.findall(r"^check \S+ \S{12}$", old, re.M)
assert f"check $D/stage339/one339.py {sha('stage339/one339.py')}" in checks
checks += [f"check $D/stage342/{f} {sha('stage342/' + f)}" for f in ("own342.py", "own_region.py")]
path = re.search(r"^export PYTHONPATH=(.*)$", old, re.M)[1]
flags = re.search(r'--adni "\$A" --bank2.*?--ashs "[^"]+"', old, re.S)[0]
(H / "job_s342.sh").write_text(f"""#!/bin/bash
# Stage 342 (rules: causal/stage342/NOTES.md). One CPU job, nothing trained; written by make_job.py. Writes adni/stage342/: group results only; it refuses to finish if
# an output holds a subject ID. Always exits 0, because a non-zero exit makes Run:ai start the pod again; the last line says how it ended.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage342
stop() {{ echo "$(date '+%F %T') REGION TEST FAILED: $*"; exit 0; }}
check() {{ # FILE SHA
    [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"
}}
{chr(10).join(checks)}
export PYTHONPATH=$D/stage342:{path}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
echo "$(date '+%F %T') stage 342 region test on $(hostname)"
python "$D/stage339/one339.py" files --adni "$A" || stop "a code file is not the named one"
mkdir -p "$O"
python "$D/stage342/own342.py" run "$O/result.json" --measures "$D/stage304/quick/measures.json" {flags} \\
    > "$O/run.log" 2>&1 || stop "run: $(tail -n 1 "$O/run.log" | cut -c1-200)"
n=$(cat "$O/result.json" "$O/run.log" | grep -a -c -E '[0-9]{{3}}_S_[0-9]{{3,5}}' || true)
[ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
python "$D/stage342/own342.py" rule "$O/result.json" --out "$O/rule.txt" || stop "rule"
echo "$(date '+%F %T') REGION TEST DONE"
""")
print("job_s342.sh:", len(checks), "files checked")
