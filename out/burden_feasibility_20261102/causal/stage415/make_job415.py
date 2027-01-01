"""Writes stage 415's CPU job from stage 406's: its checks of helper files and its flags; this stage's own steps."""
import hashlib
import re

sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:12]
old = open("../stage406/job_read406.sh").read()
head = old[: old.index("check $H/")].replace("# Stage 406 (rules: causal/stage406/rules_frozen.md), the first CPU job: readings. Nothing is trained; written by make_jobs406.py.", "# Stage 415 (rules: causal/stage415/NOTES.md), the CPU job: the comparison. Nothing is trained; written by make_job415.py.")
head = head.replace("adni/stage406", "adni/stage415").replace("H=$D/stage406", "H=$D/stage415")
assert head.count("406") == 0, head
checks = [x for x in old.splitlines() if x.startswith(("check $", "check eval")) and not x.startswith("check $H/") and not re.search(r"stage330/joined|stage352/joined|stage375/joined", x)]
mine = [f"check $H/{f} {sha(f)}" for f in ("NOTES.md", "read415.py")] + [f"check $D/stage406/read406.py {sha('../stage406/read406.py')}"]
known = {"s": {42: "8f8d0ba8fc6c", 1: "f0a165c58f89", 2: "e36dc258eb2e"}, "q": {42: "803cb3936fd1", 1: "3fd67c278a25", 2: "09a1c980dd15"}}
name = "adni_n4_96_codebatch_predict0_c512_20k_j1p5_{}_scanonly_s{}_step20000.npz"
mine += [f"check $A/stage{d}/exports/{name.format(loss, s)} {known[k][s]}" for k, d, loss in (("s", 333, "aeenc"), ("q", 344, "aerecon")) for s in (42, 1, 2)]
mine += ["check $A/stage406/ids.npy 4536ed32a42e", "check $A/stage406/c42.npz b603b0664ea9", "check $A/stage406/parts/code_c42.npz 5d270af28ac8", "check $A/stage406/bias_run/bias/code_c42_0_side.npz db9b2e23637f"]
body = old[old.index('mkdir -p "$O/logs"'): old.index('for x in "R1 ')]
body = re.sub(r"rules sha256 .*", 'rules sha256 $(sha256sum "$H/NOTES.md" | cut -c1-64)"', body).replace("stage 406 read", "stage 415 comparison").replace("PYTHONPATH=$H:", "PYTHONPATH=$H:$D/stage406:").replace("{'read406'", "{'read415': 'stage415', 'read406'")
steps = """for s in 42 1 2; do [ -e "$O/DONE_s$s" ] || stop "the training of seed $s is not done"; done
step() { # COMMAND ARGS...
    python "$H/read415.py" "$1" "$O" --adni "$A" "${@:2}" > "$O/logs/$1.log" 2>&1 || stop "$1: $(grep -v '^ARM\\|^BIAS' "$O/logs/$1.log" | tail -n 1 | cut -c1-250)"
    echo "$(date '+%F %T') $1: $(tail -n 1 "$O/logs/$1.log" | cut -c1-300)"
}
step arms --jobs 14
step result
clean "$O"/{result,gate}.json "$O/rule.txt" "$O"/logs/*.log
echo "$(date '+%F %T') READING DONE"
step bias --jobs 10
step biasresult
clean "$O"/bias.json "$O/bias.txt" "$O"/logs/*.log
echo "$(date '+%F %T') JOB DONE comparison"
"""
open("job_score415.sh", "w").write(head + "\n".join(mine + checks) + "\n" + body + steps)
