"""Writes stage 431's two jobs from stage 425's: their head and checks of helper files; this stage's own steps.   python make_jobs431.py   (cluster_checks.txt: the saved inputs)"""
import hashlib

sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:12]
mine = lambda *f: "".join(f"check $H/{x} {sha(x)}\n" for x in f)
inputs = open("cluster_checks.txt").read().splitlines()


def parts(name, what):
    t = open(f"../stage425/{name}").read()
    i, j = t.index("check $"), t.index('mkdir -p "$O/logs"')
    head = t[:i].replace("Stage 425", "Stage 431").replace("stage425", "stage431")
    a, b = head.index("# Stage 431"), head.index("\n", head.index("# Stage 431"))
    head = head[:a] + f"# Stage 431 (rules: causal/stage431/NOTES.md), {what}. Nothing is trained; written by make_jobs431.py." + head[b:]
    return head, [x for x in t[i:j].splitlines() if "$H/" not in x], t[j:]


head, checks, body = parts("job_export425.sh", "the GPU job: inner layers of nine saved networks for new people")
checks = [x for x in checks if not x.startswith("check $A/stage") or "stage276/extra" in x]
checks += [x for x in inputs if "/stage406/" in x or "people.npz" in x or "/stage425/codes/" in x or "parcels" in x]
body = body.replace("stage 425", "stage 431").replace('"export425": "stage425"', '"export431": "stage431"').replace("export425.py", "export431.py").replace("--limit 6000", "--limit 1200")
assert "425" not in head + body, [x for x in (head + body).splitlines() if "425" in x]
open("job_export431.sh", "w").write(head + "\n".join(checks) + "\n" + mine("NOTES.md", "export431.py") + body)

head, checks, body = parts("job_score425.sh", "the job without a graphics card: readings and bias")
checks = [x for x in checks if "$A/stage276" not in x and "new417" not in x and "core410" not in x]
checks += [x for x in inputs if "/stage425/" in x] + [f"check $D/stage425/{f} {sha('../stage425/' + f)}" for f in ("score425.py", "measures425.json")]
body = body[: body.index("[ -z ")].replace("stage 425", "stage 431").replace("'score425': 'stage425', 'new417': 'stage417'", "'score431': 'stage431', 'score425': 'stage425'").replace("PYTHONPATH=$H:", "PYTHONPATH=$H:$D/stage425:").replace("$D/stage417:", "")
steps = """[ -z "${S425_STUDIES:-}" ] || stop "a setting of the tests is on"
grep -q '"E5 finite": true' "$O/report.json" 2> /dev/null || stop "the export has not ended well"
step() { # COMMAND ARGS...
    python "$H/score431.py" "$1" "$O" --adni "$A" "${@:2}" > "$O/logs/$1.log" 2>&1 || { clean "$O/logs/$1.log"; stop "$1: $(tail -n 1 "$O/logs/$1.log" | cut -c1-250)"; }
    clean "$O/logs/$1.log"; echo "$(date '+%F %T') $1: $(tail -n 1 "$O/logs/$1.log" | cut -c1-300)"
}
step read --jobs 10
step bias --jobs 9
step result
python "$H/recount431.py" "$O" "$A" > "$O/logs/recount.log" 2>&1
clean "$O"/{gate,result,report}.json "$O/rule.txt" "$O/measures.csv" "$O"/logs/*.log
tail -n 1 "$O/logs/recount.log" | grep -qx "RECOUNT AGREES" || stop "the second program: $(tail -n 1 "$O/logs/recount.log" | cut -c1-200)"
echo "$(date '+%F %T') JOB DONE scoring, the second program agrees"
"""
head = head.replace(" GIF=/nfs/project/AMIGO", "")
open("job_score431.sh", "w").write(head + "\n".join(checks) + "\n" + mine("NOTES.md", "score431.py", "recount431.py") + body + steps)
