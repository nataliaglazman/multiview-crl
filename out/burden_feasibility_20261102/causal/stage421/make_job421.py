"""Writes stage 421's job without a graphics card from stage 420's: its checks of helper files and its flags; this stage's own steps."""
import hashlib

sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:12]
old = open("../stage420/job_final420.sh").read()
i = old.index("check $")
head = old[:i].replace("Stage 420 (rules: causal/stage420/NOTES.md)", "Stage 421 (rules: causal/stage421/NOTES.md)").replace("make_jobs420.py", "make_job421.py").replace("adni/stage420", "adni/stage421").replace("H=$D/stage420", "H=$D/stage421")
assert "420" not in head, head
checks = [x for x in old.splitlines() if x.startswith(("check $", "check eval")) and "$H/" not in x and "$A/stage415/" not in x and "$A/stage333/" not in x and "c512_20k_j1p5" not in x]
checks += open("cluster_checks.txt").read().splitlines() + [f"check $D/stage420/read420.py {sha('../stage420/read420.py')}"] + [f"check $H/{f} {sha(f)}" for f in ("NOTES.md", "read421.py")]
body = old[old.index('mkdir -p "$O/logs"'): old.index('grep -q "^STYLE COMPLETE"')]
body = body.replace("stage 420 final", "stage 421 comparison").replace("PYTHONPATH=$H:", "PYTHONPATH=$H:$D/stage420:").replace("{'read420': 'stage420'", "{'read421': 'stage421', 'read420': 'stage420'").replace("$H/read420.py", "$H/read421.py")
steps = """for s in 42 1 2; do [ -e "$O/DONE_s$s" ] || stop "the training of seed $s is not done"; done
step arms --jobs 14
step result
clean "$O"/{result,gate}.json "$O/rule.txt" "$O"/logs/*.log
echo "$(date '+%F %T') READING DONE"
step bias --jobs 10
step biasresult
clean "$O"/bias.json "$O/bias.txt" "$O"/logs/*.log
echo "$(date '+%F %T') JOB DONE comparison"
"""
open("job_score421.sh", "w").write(head + "\n".join(checks) + "\n" + body + steps)
