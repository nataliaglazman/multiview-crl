"""Stage 366: writes job_score.sh from stage 350's: its file checks, its environment and its way of running parts; the parts and the end are this stage's."""
import hashlib
import re
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
sha = lambda f: hashlib.sha256((H / f).read_bytes()).hexdigest()[:12]
old = (H.parent / "stage350/job_score.sh").read_text()
checks = [x for x in old.splitlines() if x.startswith("check $") and not re.search(r"stage350/(rules350|score350|net350)|stage288|stage317|stage323c?/parts", x)]
for x in Path(sys.argv[1]).read_text().split("\n"):  # sha256 FILE, of stage 350's saved parts and W16 on the cluster
    if x.strip():
        s, f = x.split()
        checks.append(f"check $A/{f.removeprefix('adni/')} {s[:12]}")
checks += [f"check $D/stage366/{f} {sha(f)}" for f in ("one366.py", "rules366.md")]
one = re.search(r"\none\(\) \{.*?\nexport -f one\n", old, re.S)[0]
one = (one.replace("# TEST CODE HOW CHUNK", "# CODE HOW CHUNK").replace("f=$1_$2_$3_${4/\\//of}", "f=bias_$1_$2_${3/\\//of}").replace('one350.py" "$1" "$T', 'one366.py" bias "$T')
       .replace('--kind "$2" --how "$3" --chunk "$4" --w16 "$O/joined/W16_s0.npz"', '--kind "$1" --how "$2" --chunk "$3" --w16 "$A/stage350/joined/W16_s0.npz"'))
assert "one350" not in one and "$4" not in one and one.count("one366.py") == 1 and "bias_$1_$2" in one
paths = re.search(r"export PYTHONPATH=\$H:\$D/stage339.*", old)[0].replace("$H:", "$H:$D/stage350:")
modules = re.search(r"python - <<'END'.*?\nEND\n", old, re.S)[0].replace('{"one339"', '{"one350": "stage350", "one339"')
(H / "job_score.sh").write_text(r"""#!/bin/bash
# Stage 366 (rules: causal/stage366/NOTES.md): one CPU job, nothing trained; written by make_job.py. Stage 350's bias test on region codes and whole-brain codes side by side.
# Writes adni/stage366/: group results only; it refuses to finish if an output holds a subject ID. Always exits 0, because a non-zero exit makes Run:ai start the pod again;
# the last line says how it ended. A pod that is started again keeps the parts that are done.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni H=$D/stage366
export O=$A/stage366
stop() { echo "$(date '+%F %T') SCORING FAILED: $*"; exit 0; }
export T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
check() { # FILE SHA
    [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"
}
@CHECKS@
echo "$(date '+%F %T') stage 366 scoring on $(hostname); rules sha256 $(sha256sum "$H/rules366.md" | cut -c1-64)"
mkdir -p "$O/logs" "$O/parts"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 THREADS=2
SHIM=out/regional_pilot_20261028/shim:.
@PATHS@
@MODULES@@ONE@
parts() { python "$H/one366.py" list; } # CODE HOW CHUNK
[ "$(parts | wc -l)" = 126 ] || stop "the list of parts"
parts | xargs -P 14 -L 1 bash -c 'one "$@"' _ || stop "a part failed: $(tail -q -n 1 "$O"/logs/bias_*.log | grep -v '^PART' | head -n 2 | cut -c1-160 | tr '\n' ' ')"
echo "$(date '+%F %T') parts done"
python "$H/one366.py" join "$O/result.json" --parts "$O/parts" --measures "$D/stage304/quick/measures.json" --adni "$A" > "$O/logs/join.log" 2>&1 || stop "join: $(tail -n 1 "$O/logs/join.log" | cut -c1-200)"
n=$(cat "$O/result.json" "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
python "$H/one366.py" rule "$O/result.json" --out "$O/rules.txt" || stop "the gate fails"
echo "$(date '+%F %T') SCORING DONE"
""".replace("@CHECKS@", "\n".join(checks)).replace("@PATHS@", paths).replace("@MODULES@", modules).replace("@ONE@", one.lstrip("\n")))
print("job_score.sh:", len(checks), "files checked")
