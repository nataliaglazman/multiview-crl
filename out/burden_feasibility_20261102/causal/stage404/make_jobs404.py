"""Writes the checksums of this stage's own code into its job scripts (job_train404.sh, job_cpu404.sh, whole404.py) and writes job_read404.sh (the head of stage 384's reading job).
   python make_jobs404.py   (in causal/stage404, after make_warm404.py)"""
import hashlib
import re
from pathlib import Path

sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]


def fill(name, pairs):
    t = Path(name).read_text()
    for key, value in pairs.items():
        t, n = re.subn(key, value, t)
        assert n >= 1, (name, key)
    Path(name).write_text(t)


fill("whole404.py", {r'TRAINER_SHA = "\w+"': f'TRAINER_SHA = "{sha("warm.py")}"'})
own = {r"stage404/RULES.md:\w+": f"stage404/RULES.md:{sha('RULES.md')}", r"stage404/tune404.py:\w+": f"stage404/tune404.py:{sha('tune404.py')}"}
fill("job_cpu404.sh", own)
fill("job_train404.sh", own | {r"stage404/whole404.py:\w+": f"stage404/whole404.py:{sha('whole404.py')}", r"stage404/warm.py:\w+": f"stage404/warm.py:{sha('warm.py')}"})


def changed(t, pairs):
    for old, new in pairs:
        assert t.count(old) == 1, (old, t.count(old))
        t = t.replace(old, new)
    return t


r = Path("../stage384/job_read384.sh").read_text()
head = changed(r[: r.index("FLAGS=")], [
    ("# Stage 384 (rules: causal/stage384/NOTES.md), the first CPU job: readings, gates, recount. Nothing is trained; written by make_jobs384.py.",
     "# Stage 404, last job, one CPU job (rules: causal/stage404/RULES.md): the tuned contrastive model's codes read with stage 384's reader beside today's and the tuned autoencoder's. Nothing is trained; written by make_jobs404.py."),
    ("# Files with one row a person stay in adni/stage384", "# Files with one row a person stay in adni/stage404"), ("O=$D/adni/stage384 H=$D/stage384", "O=$D/adni/stage404 H=$D/stage404"), ("START stage 384 read", "START stage 404 read"),
    ("export PYTHONPATH=$H:", "export PYTHONPATH=$H:$D/stage384:"), ('sha256sum "$H/rules_frozen.md"', 'sha256sum "$H/RULES.md"'), ("for m, d in {'read384': 'stage384',", "for m, d in {'read404': 'stage404', 'read384': 'stage384',")])
head = re.sub(r"^check \$H/(\S+) \w+\n", "", head, flags=re.M)
mine = f"check $H/RULES.md {sha('RULES.md')}\ncheck $H/read404.py {sha('read404.py')}\ncheck $D/stage384/read384.py {sha('../stage384/read384.py')}\n"
assert head.count('mkdir -p "$O/logs"') == 1
Path("job_read404.sh").write_text(head.replace('mkdir -p "$O/logs"', mine + 'mkdir -p "$O/logs"') + r"""step() { # NAME COMMAND ARGS...
    local name=$1; shift
    python "$H/read404.py" "$@" > "$O/logs/$name.log" 2>&1 || stop "$name: $(grep -v '^ARM\|^GRAM\|^BIAS' "$O/logs/$name.log" | tail -n 1 | cut -c1-300)"
    echo "$(date '+%F %T') $name: $(tail -n 1 "$O/logs/$name.log" | cut -c1-600)"
}
for s in 42 1 2; do [ -s "$O/DONE_final_s$s" ] || stop "the final run of seed $s is not done"; done
[ -s "$A/stage384/local/people.npz" ] || stop "stage 384's people are not there"
step join join "$O" "$A"
step prepare prepare "$O" "$A"
step arms arms "$O" --jobs 14
step bias bias "$O" --jobs 14
step result result "$O" "$A"
step rule rule "$O"
clean "$O"/*.json "$O/rule.txt" "$O"/curves/*.json "$O"/logs/{join,prepare,arms,bias,result,rule}.log
echo "$(date '+%F %T') JOB DONE reading"
""")
print("written; rules", sha("RULES.md"), "warm.py", sha("warm.py"), "tune404.py", sha("tune404.py"), "whole404.py", sha("whole404.py"), "read404.py", sha("read404.py"))
