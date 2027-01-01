"""Writes the checksums of this stage's own files into job_train438.sh, and writes job_read438.sh from stage 424's job_read424.sh by exact, counted replacements.   python make_jobs438.py   (in causal/stage438)"""
import hashlib
import re
from pathlib import Path

sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
OWN = {f"stage438/{f}": sha(f) for f in ("RULES.md", "check438.py", "saved438.txt", "RULES_ADD.md", "inner438.py", "inner438.txt")}
t = Path("job_train438.sh").read_text()
for f, s in OWN.items():
    t, n = re.subn(re.escape(f) + r":\w{12}", f"{f}:{s}", t)
    assert n == 1, (f, n)
Path("job_train438.sh").write_text(t)

r = Path("../stage424/job_read424.sh").read_text()
assert sha("../stage424/job_read424.sh") == "a77398ea51f3"
FAINT, LEVELS = {"faint424.py": "5cdae41c7417", "groups419.json": "141ee0db53dd"}, "5dd291c00d8e"
assert all(sha(f"../stage424_faint/{f}") == s for f, s in FAINT.items())


def swap(old, new, count=1):
    global r
    assert r.count(old) == count, (old, r.count(old))
    r = r.replace(old, new)


swap("# Stage 424, last job, one CPU job (rules: causal/stage424/RULES.md): tuned contrastive against tuned autoencoder, read with stage 384's reader. Nothing is trained; written by make_jobs424.py from stage 404's job.",
     "# Stage 438, last job, one CPU job (rules: causal/stage438/RULES.md): tuned contrastive against tuned autoencoder on two new splits of the people. Nothing is trained; written by make_jobs438.py from stage 424's job.")
swap("adni/stage424", "adni/stage438", 2)
swap("H=$D/stage424", "H=$D/stage438")
swap("START stage 424 read", "START stage 438 read")
swap(f"check $H/RULES.md {sha('../stage424/RULES.md')}\n", f"check $H/RULES.md {OWN['stage438/RULES.md']}\n")
swap(f"check $H/saved424.txt {sha('../stage424/saved424.txt')}\n", f"check $H/saved438.txt {OWN['stage438/saved438.txt']}\n" + "".join(f"check $D/stage424_faint/{f} {s}\n" for f, s in FAINT.items()) + f"check $D/stage418k/levels_real418.py {LEVELS}\n")
swap(f"check $H/read424.py {sha('../stage424/read424.py')}", f"check $H/read438.py {sha('read438.py')}")
swap("PYTHONPATH=$H:$D/stage384", "PYTHONPATH=$H:$D/stage424_faint:$D/stage384")
swap("{'read424': 'stage424', ", "{'read438': 'stage438', 'faint424': 'stage424_faint', ")
swap('"$H/read424.py"', '"$H/read438.py"')
i, j = r.index('[ -e "$O/DONE_choose" ]'), r.index("step join join")
r = r[:i] + '''while read -r f sum; do case "$f" in *_t1.npy | *_flair.npy) continue ;; esac  # the scans are not read here
    [ "$(sha256sum "$A/$f" 2> /dev/null | cut -c1-12)" = "$sum" ] || stop "$f is not the saved one"
done < "$H/saved438.txt"
''' + r[j:]
swap('step bias bias "$O" --jobs 14\n', 'step bias bias "$O" --jobs 14\nstep own own "$O" "$A" --function "$D/stage418k/levels_real418.py" --jobs 14\n')
swap("grep -v '^ARM\\|^GRAM\\|^BIAS'", "grep -v '^ARM\\|^GRAM\\|^BIAS\\|^READ '")
swap("{join,prepare,arms,bias,result,rule}.log", "{join,prepare,arms,bias,own,result,rule}.log")
swap("""echo "$(date '+%F %T') JOB DONE reading"\n""", '''# the addition (RULES_ADD.md), described only: the inner layer. Whatever happens here, the reading above stands.
said=""
while read -r f sum; do case "$f" in adni/*) f=$A/${f#adni/} ;; *) f=$D/$f ;; esac; [ "$(sha256sum "$f" 2> /dev/null | cut -c1-12)" = "$sum" ] || said="$f is not the checked $sum"; done < "$H/inner438.txt"
if [ -z "$said" ]; then
    PYTHONPATH=$H:$D/stage432:$D/stage420:$D/stage415:$D/stage406:$D/stage400:$PYTHONPATH python "$H/inner438.py" read "$O" "$A" --jobs 14 > "$O/logs/inner.log" 2>&1 || said=$(grep -v '^ARM' "$O/logs/inner.log" | tail -n 1 | cut -c1-300)
fi
if [ -z "$said" ]; then said=$(tail -n 1 "$O/logs/inner.log" | cut -c1-300); else said="INNER LAYER NOT READ: $said"; fi
grep -a -q -E '[0-9]{3}_S_[0-9]{3,5}' <<< "$said" && said="INNER LAYER NOT READ: a subject ID in its words"
echo "$(date '+%F %T') $said"
echo "$(date '+%F %T') JOB DONE reading"
''')
for f in ("inner438.py", "inner438.txt", "RULES_ADD.md"):
    swap(f"check $H/RULES.md {OWN['stage438/RULES.md']}\n", f"check $H/RULES.md {OWN['stage438/RULES.md']}\ncheck $H/{f} {OWN['stage438/' + f]}\n")
assert not re.search(r"424", r.replace("from stage 424's job", "").replace("stage424_faint", "").replace("faint424", "")), [x for x in r.splitlines() if "424" in x]
Path("job_read438.sh").write_text(r)
print("written;", " ".join(f"{f} {sha(f)}" for f in ("RULES.md", "check438.py", "read438.py", "saved438.txt", "job_train438.sh", "job_read438.sh")))
