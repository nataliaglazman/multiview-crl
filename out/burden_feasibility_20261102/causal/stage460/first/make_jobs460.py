"""Writes stage 460's two job scripts from the jobs of stage 425 (export) and of stage 431's third scoring: their head and checks of helper files; this stage's own steps.   python make_jobs460.py"""
import hashlib

import nets460 as N

sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:12]
mine = lambda *f: "".join(f"check $H/{x} {sha(x)}\n" for x in f)
seen = open("cluster_checks.txt").read().splitlines()  # made on the cluster: saved ADNI codes, lists of people, stage 425's files


def swap(t, *pairs):
    for a, b, n in pairs:
        assert t.count(a) == n, (a, t.count(a))
        t = t.replace(a, b)
    return t


def head(t, what):
    t = t[: t.index("check $")]
    i, j = t.index("# Stage"), t.index("# Files with one row")
    return t[:i] + f"# Stage 460 (rules: causal/stage460/NOTES.md), {what}. Nothing is trained; written by make_jobs460.py.\n" + t[j:]


saved = [f"$A/{N.NEW[k][5]}/{N.NEW[k][2].format(s)}_step{N.NEW[k][3]:05d}.npz" for k in N.NEW for s in N.SEEDS]
LISTS = ["$A/stage246/extra/bank/train_ids.npy", "$A/stage276/extra192/train_ids.npy", "$A/bank_n4_96/test_ids.npy", "$A/bank_n4_192/test_ids.npy", "$A/bank_n4_96/bank_meta.json", "$A/bank_n4_192/bank_meta.json", "$A/stage276/extra_keep.npy", "$A/stage425/people.npz"]


def of(files):
    out = [x for x in seen if x.split()[1] in files]
    assert sorted(x.split()[1] for x in out) == sorted(files), set(files) - {x.split()[1] for x in out}
    return "".join(x + "\n" for x in out)


# the export
t = open("../stage425/job_export425.sh").read()
body = t[t.index('mkdir -p "$O/logs"'):]
a, b = body.index("export PYTHONPATH="), body.index("nvidia-smi")
body = body[:a] + """export PYTHONPATH=$H:$D/stage384:$D:out/regional_pilot_20261028/shim:.
python - <<'END' || stop "a module comes from another place"
import importlib

for m, d in {"export460": "stage460", "nets460": "stage460", "export384": "stage384"}.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
""" + body[b:]
body = swap(body, ("stage 425 export", "stage 460 export", 1), ('"$H/export425.py"', '"$H/export460.py"', 1), ("--limit 6000", "--limit 3600", 1))
t = head(t, "the GPU job: the codes of 24 saved networks for stage 425's people").replace("adni/stage425", "adni/stage460").replace("H=$D/stage425", "H=$D/stage460").replace("keeps the pieces that are done", "keeps the networks that are finished")
t += f"check $D/stage384/export384.py {sha('../stage384/export384.py')}\n" + of(LISTS + saved) + mine("NOTES.md", "nets460.py", "export460.py") + body
assert "425 (" not in t and "stage425/" not in t.replace("$A/stage425/people.npz", ""), [x for x in t.splitlines() if "stage425/" in x]
open("job_export460.sh", "w").write(t)

# the scoring
t = open("../stage431/third/job_431c.sh").read()
checks = [x for x in t.splitlines() if x.startswith(("check $", "check eval")) and "$A/" not in x and "$H/" not in x]
body = t[t.index('mkdir -p "$O/logs"'): t.index("second() {")]
i, j = body.index("[ -e \"$O/layers\" ]"), body.index("export PYTHONUNBUFFERED")
body = body[:i] + body[j:]
i, j = body.index("grep -q '\"E5 finite\""), body.index("step() {")
body = body[:i] + 'grep -q \'"E5 finite": true\' "$O/report.json" 2> /dev/null || stop "the export has not ended well"\n' + body[j:]
body = swap(body, ("stage 431 third scoring, $1 on", "stage 460 scoring on", 1), ('"$H/NOTES_third.md"', '"$H/NOTES.md"', 1), ("PYTHONPATH=$H:$D/stage425:", "PYTHONPATH=$H:$D/stage431c:$D/stage425:", 1), ("{'score431': 'stage431c'", "{'score460': 'stage460', 'nets460': 'stage460', 'score431': 'stage431c'", 1), ('"$H/score431.py"', '"$H/score460.py"', 1))
body += """agrees() { # NAME: how the second program ended
    clean "$O/logs/$1.log"
    tail -n 1 "$O/logs/$1.log" | grep -qx "RECOUNT AGREES" && echo "$(date '+%F %T') $1: the second program agrees" || { echo "$(date '+%F %T') $1: THE SECOND PROGRAM: $(tail -n 1 "$O/logs/$1.log" | cut -c1-200)"; bad="$bad $1"; }
}
bad=""
step read --jobs 12
step result
clean "$O"/{known,way,result}.json "$O/rule.txt" "$O/measures.csv"
echo "$(date '+%F %T') bias and the second program side by side"
python "$H/recount460.py" "$O" "$A" readings 6 > "$O/logs/recount.log" 2>&1 & other=$!
step bias --jobs 9
step biasresult
clean "$O"/bias.{json,txt}
wait $other
agrees recount
python "$H/recount460.py" "$O" "$A" bias > "$O/logs/recount_bias.log" 2>&1
agrees recount_bias
[ -z "$bad" ] || stop "everything ran; the second program does not agree:$bad"
echo "$(date '+%F %T') JOB DONE scoring, the second program agrees"
"""
old = [f"$A/stage425/codes/{k}{s}.npz" for k in N.OLD for s in N.SEEDS] + [f"$A/stage425/parts/{k}{s}.npz" for k in N.OLD for s in N.SEEDS] + [f"$A/stage425/bias/n{s}.npz" for s in N.SEEDS]
t = head(t, "the job without a graphics card: readings and bias").replace("adni/stage431c", "adni/stage460").replace("H=$D/stage431c", "H=$D/stage460")
t += "\n".join(checks) + f"\ncheck $D/stage431c/score431.py {sha('../stage431/third/score431.py')}\n" + of(["$A/stage425/people.npz", *old]) + mine("NOTES.md", "nets460.py", "score460.py", "recount460.py") + body
assert "layers" not in t
open("job_score460.sh", "w").write(t)
