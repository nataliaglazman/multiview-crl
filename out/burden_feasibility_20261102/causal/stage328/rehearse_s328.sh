#!/bin/bash
# Stage 328: rehearsal on this PC of the job itself (its checks, all 311 parts, the join, the subject-ID check, the rules) with made-up people in place of ADNI.
# No real data is read. Everything it writes is in a folder that is removed at the end.
#   bash rehearse_s328.sh [PROCS]
set -euo pipefail
cd "$(dirname "$0")"
P=$(cd .. && pwd) STUDY=$(cd ../.. && pwd) ROOT=$(cd ../../../.. && pwd) HERE=$PWD
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
export PATH=$HOME/miniconda3/envs/monai_env/bin:$PATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$P/stage328:$P/stage323:$P/stage318:$P/stage305:$P/stage304/quick:$P/stage281:$P/stage260:$P/stage251:$P/stage187:$P/stage208:$P/stage90:$STUDY:$ROOT/out/regional_pilot_20261028/shim:$ROOT
D=$W/out/burden_feasibility_20261102
mkdir -p "$D/stage328" "$D/stage304/quick" "$D/adni/logs"
nice python world328.py make "$W/world" better > /dev/null
mv "$W/world/adni"/* "$D/adni/"; cp "$W/world"/{codes328,sets328}.json "$D/stage328/"; cp "$W/world/measures.json" "$D/stage304/quick/"
# pairs328.py with the made-up tables and the looser control line that six measures and ten studies need
{ echo "import world318 as X, ways323; ways323.CONTROL = .1; KEPT = X.tables(); KEPT.__enter__()"; cat pairs328.py; } > "$D/stage328/pairs328.py"
for f in stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv; do mkdir -p "$D/adni/$(dirname $f)"; echo made-up > "$D/adni/$f"; done
# the job as it is, but for: the checksums of the made-up files, processes and threads. The study's code goes to the places it has on the cluster, each file the one
# that the job names (found here by name and checksum), so a file that the job forgets to name is missed here too
python - "$HERE/job_s328.sh" "$D" "$STUDY" "$ROOT" "${1:-4}" <<'PY'
import hashlib, re, shutil, sys
from pathlib import Path

job, D, STUDY, ROOT, procs = Path(sys.argv[1]).read_text(), *map(Path, sys.argv[2:5]), sys.argv[5]
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
known, lines, made, code = {}, [], 0, 0
for f in (*(STUDY / "causal/stage328/from_cluster").glob("*.py"), *STUDY.glob("*.py"), *STUDY.glob("causal/stage*/**/*.py"), *STUDY.glob("causal/stage*/**/*.json")):
    known.setdefault(f.name, []).append(f)
for x in job.splitlines():
    m = re.fullmatch(r"check \$([AD])/(\S+) (\S{12})", x)
    if m:
        f = D / ("adni" if m[1] == "A" else "") / m[2]
        if f.exists():
            x, made = f"check ${m[1]}/{m[2]} {sha(f)}", made + 1
        else:
            same = [g for g in known.get(f.name, []) if sha(g) == m[3]]
            assert same, f"no {f.name} with checksum {m[3]} on this PC"
            f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(same[0], f)
            code += 1
    if x.startswith("export PYTHONPATH="):
        x += f":{ROOT}/out/regional_pilot_20261028/shim:{ROOT}"
    lines.append(x.replace("xargs -P 8", f"xargs -P {procs}").replace("THREADS=4", "THREADS=1"))
for f in ("world318.py",):  # the made-up people
    shutil.copy(STUDY / "causal/stage318" / f, D / "stage318" / f)
(D / "stage328/job_s328.sh").write_text("\n".join(lines) + "\n")
print(made, "made-up files and", code, "of the study's scripts, each the one that the job names")
PY
unset PYTHONPATH
run() { nice bash "$D/stage328/job_s328.sh" >> "$D/adni/logs/stage328.log" 2>&1; tail -n "${1:-1}" "$D/adni/logs/stage328.log" | cut -c1-200; }
echo "1. a changed code file:"; cp "$D/adni/stage313/exports/R1_s42.npz" "$W/keep.npz"; echo x >> "$D/adni/stage313/exports/R1_s42.npz"; run; mv "$W/keep.npz" "$D/adni/stage313/exports/R1_s42.npz"
echo "2. a changed script:"; cp "$D/stage328/pairs328.py" "$W/keep.py"; echo "# x" >> "$D/stage328/pairs328.py"; run; mv "$W/keep.py" "$D/stage328/pairs328.py"
echo "3. the whole job:"
time (cd "$W"; D=out/burden_feasibility_20261102; eval "$(grep '^export PYTHONPATH=' "$D/stage328/job_s328.sh")"; cp "$HERE/fill328.py" "$D/stage328/"; nice python "$D/stage328/fill328.py" "$D/stage328/job_s328.sh" "${1:-4}")
time run 6
tail -n 1 "$D/adni/logs/stage328.log" | grep -q "TEST DONE" || { echo "the job did not finish"; exit 1; }
echo "4. started again, one part missing:"; rm "$D/adni/stage328/parts/bias_P64_side_2of6.npz"; cp "$D/adni/stage328/rule.txt" "$W/rule.txt"; time run; cmp "$W/rule.txt" "$D/adni/stage328/rule.txt" && echo "the same rules"
echo "5. a subject ID in a log:"; echo "123_S_4567" >> "$D/adni/stage328/logs/bias_R1_T1_0of6.log"; run
grep -c "" "$D/adni/stage328/rule.txt"; grep -E "THE CONTRASTIVE LOSS|over the widths|RULE|PASS|FAIL" "$D/adni/stage328/rule.txt" | cut -c1-200
PYTHONPATH=$P/stage328 python check328.py "$D/adni/stage328/result.json" "$D/adni/stage328/parts" "$D/adni" "$D/stage304/quick/measures.json" "$D/stage328/sets328.json" | tail -n 1
