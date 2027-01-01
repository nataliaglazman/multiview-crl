"""Writes stage 432's scoring job from stage 430's: its head, checks of helper files and steps; this stage's export and inputs.   python make_score432.py   (cluster_checks.txt: the saved inputs)"""
import hashlib

sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:12]
t = open("../stage430/job_score430.sh").read()
i, j = t.index("check $"), t.index('mkdir -p "$O/logs"')
head, checks, body = t[:i], t[i:j].splitlines(), t[j:]
head = head.replace("Stage 430", "Stage 432").replace("stage430", "stage432").replace("make_score430.py", "make_score432.py")
mine = open("cluster_checks.txt").read().splitlines()
checks = [x for x in checks if "$H/" not in x and not x.startswith(("check $A/stage4", "check $A/stage3")) or "stage371" in x]
have = {x.split()[1] for x in checks}
checks += [x for x in mine if x.split()[1] not in have] + [f"check $H/{f} {sha(f)}" for f in ("NOTES.md", "warm.py", "read430.py", "export432.py", "read432.py", "recount432.py")]
body = body.replace("stage 430", "stage 432").replace("'read430': 'stage430'", "'read432': 'stage432', 'export432': 'stage432', 'warm': 'stage432', 'read430': 'stage432'").replace("$H/read430.py", "$H/read432.py").replace("^STYLE' ", "^STYLE\\|^COUNT' ")
k = body.index("for k in 64 1024")
steps = """for s in 42 1 2; do [ -e "$O/DONE_s$s" ] || stop "seed $s is not trained"; done
python "$H/export432.py" --adni "$A" --out "$O" --jobs 8 > "$O/logs/export.log" 2>&1
tail -n 1 "$O/logs/export.log" | grep -qx "EXPORT COMPLETE" || stop "export: $(tail -n 1 "$O/logs/export.log" | cut -c1-250)"
echo "$(date '+%F %T') export done"
step arms --jobs 10
step result
python "$H/recount432.py" "$O" "$A" > "$O/logs/recount.log" 2>&1
clean "$O"/{result,gate}.json "$O/rule.txt" "$O/measures.csv" "$O"/logs/*.log
tail -n 1 "$O/logs/recount.log" | grep -qx "RECOUNT AGREES" || stop "the second program: $(tail -n 1 "$O/logs/recount.log" | cut -c1-200)"
echo "$(date '+%F %T') READING DONE, the second program agrees"
step bias --jobs 10
step biasresult
clean "$O"/bias.json "$O/bias.txt" "$O"/logs/*.log
echo "$(date '+%F %T') JOB DONE scoring"
"""
open("job_score432.sh", "w").write(head + "\n".join(checks) + "\n" + body[:k] + steps)
