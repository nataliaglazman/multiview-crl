"""Writes stage 437's job from the last job of stage 432 (stage431/third/job_432b.sh): its head, its checks of helper files; this stage's programs, inputs and steps.   python make_job437.py"""
import hashlib

sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:12]
t = open("../stage431/third/job_432b.sh").read()
i, j, k = t.index("check $"), t.index('mkdir -p "$O/logs"'), t.index("for f in result.json draws.npz")
head = """#!/bin/bash
# Stage 437 (rules: causal/stage437/NOTES.md), its only job, no graphics card: is contrastive still ahead inside when both are tuned? Nothing is trained; written by make_job437.py.
# Files with one row a person stay in adni/stage437 on the cluster. Always exits 0 (a non-zero exit makes Run:ai start the pod again); the last line says how it ended. A pod that is
# started again keeps the pieces that are done.
""" + t[t.index("set -uo pipefail"):i].replace("stage432", "stage437")
used = ("check $H/NOTES.md", "check $H/recount432.py", "check $A/stage333", "check $A/stage344/exports", "check $A/stage415", "check $A/stage418", "check $A/stage353")
checks = [x.replace("$H/", "$D/stage432/") for x in t[i:j].splitlines() if not x.startswith(used)]
checks += open("cluster_checks.txt").read().splitlines() + [f"check $H/{f} {sha(f)}" for f in ("NOTES.md", "export437.py", "read437.py", "recount437.py")]
body = t[j:k].replace("stage 432, second program and bias", "stage 437").replace("$H/read432.py", "$H/read437.py").replace("PYTHONPATH=$H:", "PYTHONPATH=$H:$D/stage432:").replace("{'read432'", "{'read437': 'stage437', 'export437': 'stage437', 'read432'")
steps = """python "$H/export437.py" --adni "$A" --out "$O" --jobs 3 > "$O/logs/export.log" 2>&1
tail -n 1 "$O/logs/export.log" | grep -qx "EXPORT COMPLETE" || stop "export: $(tail -n 1 "$O/logs/export.log" | cut -c1-250)"
echo "$(date '+%F %T') export done"
step arms --jobs 10
step result
clean "$O"/{result,gate}.json "$O/rule.txt" "$O/measures.csv" "$O"/logs/*.log
python "$H/recount437.py" "$O" "$A" 10 > "$O/logs/recount.log" 2>&1
clean "$O"/logs/*.log
tail -n 1 "$O/logs/recount.log" | grep -qx "RECOUNT AGREES" || stop "the second program: $(tail -n 1 "$O/logs/recount.log" | cut -c1-200)"
echo "$(date '+%F %T') READING DONE, the second program agrees"
step bias --jobs 10
there() { for x in p8 code; do for k in s t q u; do for s in 42 1 2; do [ -s "$A/stage432/bias_run/bias/${x}_$k${s}_0_side.npz" ] || return 1; done; done; done; }
for ((n = 0; n < ${WAIT:-180}; n++)); do there && break; sleep 30; done  # stage 432's own bias may still be under way
there || stop "the reading is done, but stage 432's bias is not there"
step biasresult
clean "$O"/bias.json "$O/bias.txt" "$O"/logs/*.log
echo "$(date '+%F %T') JOB DONE, the second program agrees"
"""
open("job_437.sh", "w").write(head + "\n".join(checks) + "\n" + body + steps)
