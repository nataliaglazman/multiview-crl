"""Writes stage 423's comparison job from stage 421's: its checks of helper files and flags; this stage's own steps."""
import hashlib

sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:12]
old = open("../stage421/job_score421.sh").read()
i = old.index("check $")
head = old[:i].replace("Stage 421 (rules: causal/stage421/NOTES.md)", "Stage 423 (rules: causal/stage423/RULES.md)").replace("make_job421.py", "make_job423.py").replace("adni/stage421", "${S423_O:-adni/stage423/read}").replace("H=$D/stage421", "H=$D/stage423")
assert "421" not in head, head
checks = [x for x in old.splitlines() if x.startswith(("check $", "check eval")) and "$H/" not in x and "/F16_" not in x] + [f"check $H/{f} {sha(f)}" for f in ("read423.py", "sizes422.json")]
body = old[old.index('mkdir -p "$O/logs"'): old.index("for s in 42 1 2; do")]
body = body.replace("stage 421 comparison", "stage 423 comparison").replace("NOTES.md", "RULES.md").replace("{'read421': 'stage421', ", "{'read423': 'stage423', ").replace("$H/read421.py", "$H/read423.py")
assert "421" not in body, [x for x in body.splitlines() if "421" in x]
steps = """step arms --jobs 14
step result
clean "$O"/{result,gate}.json "$O/rule.txt" "$O"/logs/*.log
echo "$(date '+%F %T') READING DONE"
step bias --jobs 10
step biasresult
clean "$O"/bias.json "$O/bias.txt" "$O"/logs/*.log
echo "$(date '+%F %T') JOB DONE comparison"
"""
open("job_score423.sh", "w").write(head + "\n".join(checks) + "\n" + body + steps)
