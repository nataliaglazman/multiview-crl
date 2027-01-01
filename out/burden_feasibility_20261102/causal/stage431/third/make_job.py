"""Writes the two parts of the third scoring job from the earlier jobs, and the script that runs them one after the other.   python make_job.py"""
import hashlib

sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:12]


def swap(t, *pairs):
    for a, b, n in pairs:
        assert t.count(a) == n, (a, t.count(a))
        t = t.replace(a, b)
    return t


t = open("../second/job_score431.sh").read()
i = t.index("check $H/NOTES_second.md"); j = t.index('mkdir -p "$O/logs"')
t = t[:i] + "".join(f"check $H/{f} {sha(f)}\n" for f in ("NOTES_third.md", "score431.py", "recount431.py")) + t[j:]
t = swap(t, ("$D/adni/stage431b H=$D/stage431b", "$D/adni/stage431c H=$D/stage431c", 1), ("'score431': 'stage431b'", "'score431': 'stage431c'", 1), ('"$H/NOTES_second.md"', '"$H/NOTES_third.md"', 1), ("stage 431 second scoring", "stage 431 third scoring, $1", 1))
t = t[: t.index("step read --jobs 10")] + '''second() { # NAME COMMAND...: the second program
    "${@:2}" > "$O/logs/$1.log" 2>&1; clean "$O/logs/$1.log"
    tail -n 1 "$O/logs/$1.log" | grep -qx "RECOUNT AGREES" && echo "$(date '+%F %T') $1: the second program agrees" || { echo "$(date '+%F %T') $1: THE SECOND PROGRAM: $(tail -n 1 "$O/logs/$1.log" | cut -c1-200)"; bad="$bad $1"; }
}
bad=""
if [ "$1" = older ]; then # stage 425's codes; needs nothing of the inner layers
    step older --jobs 12
    second recount_older python "$H/recount431.py" "$O" "$A" older
    clean "$O"/older.{json,txt}
else
    step read --jobs 10
    step result
    clean "$O"/{gate,way,result}.json "$O/rule.txt" "$O/measures.csv"
    second recount python "$H/recount431.py" "$O" "$A"
    step bias --jobs 9
    step biasresult
    clean "$O"/bias.{json,txt}
fi
[ -z "$bad" ] || stop "everything ran; the second program does not agree:$bad"
echo "$(date '+%F %T') JOB DONE $1, the second program agrees"
'''
t = t.replace("second/make_job.py", "third/make_job.py").replace("second scoring", "third scoring").replace("second/NOTES_second.md", "third/NOTES_third.md").replace("adni/stage431b on", "adni/stage431c on")
assert "431b" not in t, [x for x in t.splitlines() if "431b" in x]
open("job_431c.sh", "w").write(t)

t = open("../../stage432/job_score432.sh").read()
i = t.index("for s in 42 1 2; do [ -e"); j = t.index('step bias --jobs 10')
t = t[:i] + '''for f in result.json draws.npz DONE_s42 DONE_s1 DONE_s2; do [ -s "$O/$f" ] || stop "$f is missing"; done
check $D/stage431c/recount432.py SHA
[ -e "$O/logs/recount_first.log" ] || cp "$O/logs/recount.log" "$O/logs/recount_first.log"
python "$D/stage431c/recount432.py" "$O" "$A" > "$O/logs/recount.log" 2>&1
clean "$O"/{result,gate}.json "$O/rule.txt" "$O/measures.csv" "$O"/logs/*.log
said=$(tail -n 1 "$O/logs/recount.log" | cut -c1-200); echo "$(date '+%F %T') the second program: $said"
'''.replace("SHA", sha("recount432.py")) + t[j:]
t = swap(t, ("START stage 432 comparison", "START stage 432, second program and bias", 1), ('echo "$(date \'+%F %T\') JOB DONE scoring"', '[ "$said" = "RECOUNT AGREES" ] || stop "everything ran; the second program: $said"\necho "$(date \'+%F %T\') JOB DONE scoring, the second program agrees"', 1))
open("job_432b.sh", "w").write(t)
open("job_both.sh", "w").write('''#!/bin/bash
# One job without a graphics card, three parts that don't need each other: stage 425's codes read by the other three studies; stage 431's third scoring; stage 432's second program and bias.
# One part's failure does not stop the next. Written by third/make_job.py.
cd "$(dirname "$0")" || exit 0
part() { bash "${@:2}" 2>&1 | sed -u "s/JOB DONE/PART $1 DONE/; s/JOB FAILED/PART $1 FAILED/" | tee "$tmp"; ends="$ends; $(tail -n 1 "$tmp" | grep -oE "PART $1 (DONE|FAILED).*" | cut -c1-200 | grep . || echo "PART $1 FAILED: it ended without a last line")"; }
tmp=$(mktemp); ends=""
part 425 job_431c.sh older
part 431 job_431c.sh main
part 432 job_432b.sh
case "$ends" in *FAILED*) echo "$(date '+%F %T') JOB FAILED in a part$ends" ;; *) echo "$(date '+%F %T') JOB DONE$ends" ;; esac
exit 0
''')
