"""Writes stage 400's two job scripts from stage 384's: its checks of helper files, its flags; this stage's own steps."""
import hashlib
import re

sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:12]
S = "../stage384/"
gpu, cpu = open(S + "job_export384.sh").read(), open(S + "job_read384.sh").read()
here = lambda *fs: "".join(f"check $H/{f} {sha(f)}\n" for f in fs)
older = lambda *fs: "".join(f"check $D/stage384/{f} {sha(S + f)}\n" for f in fs)
checks = lambda text: [x for x in text.splitlines() if x.startswith("check $") or x.startswith("check eval")]
head = lambda text: text[: text.index("check $", text.index("clean()"))]


def fresh(text, title, name):
    h = head(text)
    h = re.sub(r"# Stage 384 .*", f"# Stage 400 (rules: causal/stage400/NOTES.md), {title} Nothing is trained; written by make_jobs400.py.", h, count=1).replace("adni/stage384", "adni/stage400").replace("H=$D/stage384", "H=$D/stage400")
    tail = text[text.index('mkdir -p "$O/logs"'):text.index("export OMP_NUM")]
    return h, tail.replace("stage 384", "stage 400")


h, t = fresh(gpu, "the GPU job: averages of inner layers in small pieces.", "export")
keep = [x for x in checks(gpu) if re.search(r"one367|window330|maps330|parcels212|joined", x)]
path = re.search(r"^export PYTHONPATH=.*", gpu, re.M).group().replace("$H:", "$H:$D/stage384:")
open("job_export400.sh", "w").write(h + here("rules_frozen.md", "export400.py") + older("export384.py") + "check $A/stage384/ids.npy 4536ed32a42e\n" + "\n".join(keep) + "\n" + t + "export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4\n" + path + """
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c 'import torch; assert torch.cuda.is_available()' || stop "no GPU"
python "$H/export400.py" --adni "$A" --out "$O" --limit 1500 > "$O/logs/export.log" 2>&1
tail -n 1 "$O/logs/export.log" | grep -q "^EXPORT COMPLETE" || stop "export: $(tail -n 1 "$O/logs/export.log" | cut -c1-250)"
clean "$O/report.json" "$O"/logs/*.log
echo "$(date '+%F %T') JOB DONE export"
""")
h, t = fresh(cpu, "the CPU job: readings.", "read")
keep = [x for x in checks(cpu) if not x.startswith("check $H/")]
body = cpu[cpu.index("export OMP_NUM"):cpu.index("saved()")].replace("PYTHONPATH=$H:", "PYTHONPATH=$H:$D/stage384:").replace("{'read384'", "{'read400': 'stage400', 'read384'")
open("job_read400.sh", "w").write(h + here("rules_frozen.md", "read400.py") + older("read384.py") + "\n".join(keep) + """
check $A/stage384/ids.npy 4536ed32a42e
check $A/stage384/local/people.npz ed14c1d7d228
check $A/stage384/result.json 2610b5b3debc
check $A/stage384/features_U.npz e88609b45b8c
""" + t + body + """step() { # COMMAND ARGS...
    python "$H/read400.py" "$1" "$O" --adni "$A" "${@:2}" > "$O/logs/$1.log" 2>&1 || stop "$1: $(grep -v '^ARM\\|^GRAM' "$O/logs/$1.log" | tail -n 1 | cut -c1-250)"
    echo "$(date '+%F %T') $1: $(tail -n 1 "$O/logs/$1.log" | cut -c1-300)"
}
tail -n 1 "$O/logs/export.log" | grep -q "^EXPORT COMPLETE" || stop "the GPU job's files are not complete"
step prepare $(sed 's/--adni [^ ]*//' <<< "$FLAGS") --jobs 14
step grams --jobs 10
step arms --jobs 14
step result
clean "$O"/{report,result,gate}.json "$O/rule.txt" "$O"/logs/*.log
echo "$(date '+%F %T') JOB DONE reading"
""")
