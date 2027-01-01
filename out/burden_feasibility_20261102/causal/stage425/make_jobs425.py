"""Writes stage 425's two jobs from the jobs of stages 406 (export) and 421 (scoring): their head and checks of helper files; this stage's own steps."""
import hashlib

sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:12]
mine = lambda *f: "".join(f"check $H/{x} {sha(x)}\n" for x in f)
IDS = "[0-9]{3}_S_[0-9]{3,5}|sub-[0-9A-Za-z]|ses-[0-9A-Za-z]|EPAD[0-9]{3}"


def take(old, n, what):
    i = old.index("check $")
    head = old[:i].replace("[0-9]{3}_S_[0-9]{3,5}", IDS).replace(f"stage{n}", "stage425").replace(f"Stage {n}", "Stage 425").replace(f"make_job{'s' * (n == 406)}{n}.py", "make_jobs425.py").replace("rules_frozen.md", "NOTES.md")
    head = head.split("\n", 2)
    assert head[1].startswith("# Stage 425 (rules: causal/stage425/NOTES.md)"), head[1]
    head = "\n".join([head[0], f"# Stage 425 (rules: causal/stage425/NOTES.md), {what}. Nothing is trained; written by make_jobs425.py.", head[2]])
    assert IDS in head and str(n) not in head, head
    return head, [x for x in old.splitlines() if x.startswith(("check $", "check eval"))], old[old.index('mkdir -p "$O/logs"'):]


head, checks, body = take(open("../stage406/job_export406.sh").read(), 406, "the GPU job: the codes of 57 saved networks for new people")
checks = [x for x in checks if x.startswith("check $D") or "bank_meta" in x]
body = body.replace("stage 406", "stage 425").replace("rules_frozen.md", "NOTES.md").replace("PYTHONPATH=$H:", "PYTHONPATH=$H:$D/stage406:").replace('{"export406": "stage406"', '{"export425": "stage425", "export406": "stage406", "one367": "stage367"').replace("$H/export406.py", "$H/export425.py").replace("--limit 2700", "--limit 6000")
exports = open("cluster_checks.txt").read()  # made on the cluster: the saved codes and the people's lists
open("job_export425.sh", "w").write(head + "\n".join(checks) + f"\ncheck $D/stage406/export406.py {sha('../stage406/export406.py')}\n" + exports + mine("NOTES.md", "export425.py") + body)

head, checks, body = take(open("../stage421/job_score421.sh").read(), 421, "the job without a graphics card: readings and bias")
checks = [x for x in checks if "$A/" not in x and "$H/" not in x and "stage420" not in x and "stage415" not in x]
body = body[: body.index("FLAGS=")].replace("stage 421 comparison", "stage 425 scoring").replace("$D/stage420:$D/stage415:", "").replace("'read421': 'stage421', 'read420': 'stage420', 'read415': 'stage415'", "'score425': 'stage425', 'new417': 'stage417'").replace("$D/stage90:$D:", "$D/stage90:$D/stage417:$D:")
steps = """[ -z "${S425_STUDIES:-}" ] || stop "a setting of the tests is on"
[ -d "$GIF" ] || stop "the GIF folder is not visible"
grep -q '"E5 finite": true' "$O/report.json" 2> /dev/null || stop "the export has not ended well"
step() { # COMMAND ARGS...
    python "$H/score425.py" "$1" "$O" "${@:2}" > "$O/logs/$1.log" 2>&1 || { clean "$O/logs/$1.log"; stop "$1: $(tail -n 1 "$O/logs/$1.log" | cut -c1-250)"; }
    clean "$O/logs/$1.log"; echo "$(date '+%F %T') $1: $(tail -n 1 "$O/logs/$1.log" | cut -c1-300)"
}
step people --gif "$GIF" --bank "$A/stage276/extra192" --keep "$A/stage276/extra_keep.npy"
step read --jobs 8
step bias --jobs 8
step result
python "$H/recount425.py" "$O" "$GIF" "$A/stage276/extra192" > "$O/logs/recount.log" 2>&1
clean "$O"/{people,result,report}.json "$O/rule.txt" "$O"/logs/*.log
tail -n 1 "$O/logs/recount.log" | grep -qx "RECOUNT AGREES" || stop "the second program: $(tail -n 1 "$O/logs/recount.log" | cut -c1-200)"
echo "$(date '+%F %T') JOB DONE scoring, the second program agrees"
"""
head = head.replace("H=$D/stage425\n", "H=$D/stage425 GIF=/nfs/project/AMIGO\n")
assert "GIF=" in head
open("job_score425.sh", "w").write(head + "\n".join(checks) + f"\ncheck $D/stage417/new417.py {sha('../stage417/new417.py')}\ncheck $D/stage417/core410.py {sha('../stage417/core410.py')}\n" + "".join(x + "\n" for x in exports.splitlines() if "stage276/extra" in x) + mine("NOTES.md", "score425.py", "recount425.py", "measures425.json") + body + steps)
