"""Writes the scoring jobs of stages 427 and 428 from stage 421's: its checks of helper files and its flags; each stage's own steps.   python make_score428.py 427|428   (cluster_checks.txt of that stage: its saved inputs)"""
import hashlib
import sys

n = sys.argv[1]
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:12]
old = open("../stage421/job_score421.sh").read()
i = old.index("check $")
head = old[:i].replace("Stage 421", f"Stage {n}").replace("stage421", f"stage{n}").replace("make_job421.py", "stage 428's make_score428.py")
gone = ("$H/", "$A/stage406/", "$A/stage330/", "$A/stage384/local/gram", "$A/stage421/")
checks = [x for x in old.splitlines() if x.startswith(("check $", "check eval")) and not any(g in x for g in gone)]
checks += open(f"../stage{n}/cluster_checks.txt").read().splitlines() + [f"check $H/{f} {sha(f'../stage{n}/{f}')}" for f in ("NOTES.md", f"read{n}.py")]
body = old[old.index('mkdir -p "$O/logs"'):old.index("for s in 42 1 2; do [ -e")].replace("stage 421", f"stage {n}").replace("'read421': 'stage421'", f"'read{n}': 'stage{n}'").replace("$H/read421.py", f"$H/read{n}.py")
assert "421" not in head + body, [x for x in (head + body).splitlines() if "421" in x]
done = {"427": 'for s in 42 1 2; do [ -e "$O/DONE_s$s" ] || stop "the training of seed $s is not done"; done\n',
        "428": 'for k in one small; do for c in 64 128 256 1024; do for s in 42 1 2; do [ -e "$O/DONE_${k}_c${c}_s$s" ] || stop "${k}_c${c}_s$s is not done"; done; done; done\n'}[n]
steps = done + """step arms --jobs 14
step result
clean "$O"/{result,gate}.json "$O/rule.txt" "$O"/logs/*.log
echo "$(date '+%F %T') READING DONE"
step bias --jobs 10
step biasresult
clean "$O"/bias.json "$O/bias.txt" "$O"/logs/*.log
echo "$(date '+%F %T') JOB DONE comparison"
"""
open(f"../stage{n}/job_score{n}.sh", "w").write(head + "\n".join(checks) + "\n" + body + steps)
