"""Writes stage 420's two jobs without a graphics card from stage 415's: its checks of helper files and its flags; this stage's own steps."""
import hashlib
import re

sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:12]
old = open("../stage415/job_score415.sh").read()
head = old[: old.index("check $H/")].replace("Stage 415 (rules: causal/stage415/NOTES.md)", "Stage 420 (rules: causal/stage420/NOTES.md)").replace("written by make_job415.py", "written by make_jobs420.py").replace("adni/stage415", "adni/stage420").replace("H=$D/stage415", "H=$D/stage420")
assert "415" not in head, head
checks = [x for x in old.splitlines() if x.startswith(("check $", "check eval")) and not x.startswith("check $H/") and "stage406/" not in x] + [f"check $D/stage406/read406.py {sha('../stage406/read406.py')}", f"check $D/stage415/read415.py {sha('../stage415/read415.py')}"]
checks += open("cluster_checks.txt").read().split("\n")[:-1] + [f"check $H/{f} {sha(f)}" for f in ("NOTES.md", "read420.py")]
body = old[old.index('mkdir -p "$O/logs"'): old.index("for s in 42 1 2; do")]
body = body.replace("PYTHONPATH=$H:", "PYTHONPATH=$H:$D/stage415:").replace("{'read415': 'stage415'", "{'read420': 'stage420', 'read415': 'stage415'")
step = """step() { # COMMAND ARGS...
    python "$H/read420.py" "$1" "$O" --adni "$A" "${@:2}" > "$O/logs/$1.log" 2>&1 || stop "$1: $(grep -v '^ARM\\|^BIAS\\|^LOOK\\|^STYLE' "$O/logs/$1.log" | tail -n 1 | cut -c1-250)"
    echo "$(date '+%F %T') $1: $(tail -n 1 "$O/logs/$1.log" | cut -c1-300)"
}
"""
# job_first420.sh was written the same way and is done; it is not written again
steps = {"bias415": """[ -e "$O/first.json" ] || stop "the first job is not done"
step bias415 --jobs 3
clean "$O"/bias415.json "$O/bias415.txt" "$O"/logs/bias415.log
cat "$O/bias415.txt"
echo "$(date '+%F %T') JOB DONE bias415"
""", "final": """grep -q "^STYLE COMPLETE" "$O/logs/style.log" || stop "the changed scans' codes are not there"
grep -q "^FIRST RESULT" "$O/logs/firstresult.log" || stop "the first job is not done"
step arms --jobs 14
step result
clean "$O"/{result,gate}.json "$O/rule.txt" "$O"/logs/*.log
echo "$(date '+%F %T') READING DONE"
step bias --jobs 10
step biasresult
clean "$O"/bias.json "$O/bias.txt" "$O"/logs/*.log
echo "$(date '+%F %T') JOB DONE comparison"
"""}
for name, s in steps.items():
    open("job_bias415.sh" if name == "bias415" else f"job_{name}420.sh", "w").write(head + "\n".join(checks) + "\n" + body.replace("stage 415 comparison", f"stage 420 {name}") + step + s)
