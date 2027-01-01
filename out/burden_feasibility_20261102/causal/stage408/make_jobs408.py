"""Writes stage 408's job script from stage 406's bias job: its checks of helper files; this stage's own inputs and steps."""
import hashlib
import re

sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:12]
j = open("../stage406/job_bias406.sh").read()
for f in ("rules_frozen.md", "read406.py"):
    j, n = re.subn(rf"check \$H/{re.escape(f)} .*\n", "", j)
    assert n == 1
j = re.sub(r"# Stage 406 .*", "# Stage 408 (rules: causal/stage408/rules_frozen.md): bias left with the region networks' 8 mm averages. Nothing is trained; written by make_jobs408.py.", j, count=1)
j = j.replace("adni/stage406", "adni/stage408").replace("H=$D/stage406", "H=$D/stage408").replace("stage 406 bias", "stage 408 bias")
own = "".join(f"check $H/{f} {sha(f)}\n" for f in ("rules_frozen.md", "bias408.py")) + f"check $D/stage406/read406.py {sha('../stage406/read406.py')}\n" + "".join(f"check $A/{f} {h}\n" for h, f in (x.split() for x in open("inputs.txt")))
i = j.index("check $")
i = j.index("check $D/stage400/read400.py")
j = j[:i] + own + j[i:]
j = j.replace("PYTHONPATH=$H:", "PYTHONPATH=$H:$D/stage406:").replace("{'read406': 'stage406'", "{'bias408': 'stage408', 'read406': 'stage406'")
a, b = j.index('for x in "R1 '), j.index("step() {")
j = j[:a] + j[b:]
j = j.replace('python "$H/read406.py"', 'python "$H/bias408.py"').replace("'^ARM\\|^BIAS'", "'^PRODUCTS\\|^BIAS'")
c = j.index('tail -n 1 "$O/logs/result.log"')
j = j[:c] + '''step start --jobs 6
step bias --jobs 14
step result
clean "$O"/{gates,bias}.json "$O/bias.txt" "$O"/logs/*.log
echo "$(date '+%F %T') JOB DONE bias408"
'''
open("job_bias408.sh", "w").write(j)
