"""Writes the checksums of this stage's own files into job_train424.sh and job_cpu424.sh, and writes job_read424.sh from stage 404's job_read404.sh by exact, counted replacements.   python make_jobs424.py   (in causal/stage424)"""
import hashlib
import re
from pathlib import Path

sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
OWN = {f"stage424/{f}": sha(f) for f in ("RULES.md", "tune424.py", "saved424.txt")}
for name in ("job_train424.sh", "job_cpu424.sh"):
    t = Path(name).read_text()
    for f, s in OWN.items():
        t, n = re.subn(re.escape(f) + r":\w{12}", f"{f}:{s}", t)
        assert n == 1, (name, f, n)
    Path(name).write_text(t)

r = Path("../stage404/job_read404.sh").read_text()
assert sha("../stage404/job_read404.sh") == "f63faedde814"


def swap(old, new, count=1):
    global r
    assert r.count(old) == count, (old, r.count(old))
    r = r.replace(old, new)


swap("# Stage 404, last job, one CPU job (rules: causal/stage404/RULES.md): the tuned contrastive model's codes read with stage 384's reader beside today's and the tuned autoencoder's. Nothing is trained; written by make_jobs404.py.",
     "# Stage 424, last job, one CPU job (rules: causal/stage424/RULES.md): tuned contrastive against tuned autoencoder, read with stage 384's reader. Nothing is trained; written by make_jobs424.py from stage 404's job.")
swap("adni/stage404", "adni/stage424", 2)
swap("H=$D/stage404", "H=$D/stage424")
swap("START stage 404 read", "START stage 424 read")
swap(f"check $H/RULES.md {sha('../stage404/RULES.md')}\n", f"check $H/RULES.md {OWN['stage424/RULES.md']}\ncheck $H/saved424.txt {OWN['stage424/saved424.txt']}\n")
swap(f"check $H/read404.py {sha('../stage404/read404.py')}", f"check $H/read424.py {sha('read424.py')}")
swap("{'read404': 'stage404', ", "{'read424': 'stage424', ")
swap('"$H/read404.py"', '"$H/read424.py"')
swap('for s in 42 1 2; do [ -s "$O/DONE_final_s$s" ] || stop "the final run of seed $s is not done"; done\n', '''[ -e "$O/DONE_choose" ] || stop "nothing is chosen yet"
for arm in $(cat "$O/CHOICE_contrastive" "$O/CHOICE_autoencoder"); do
    case "$arm" in E | F | H) for s in 42 1 2; do [ -s "$O/DONE_final_${arm}_s$s" ] || stop "the final run of set-up $arm, seed $s is not done"; done ;; C | D) ;; *) stop "no set-up $arm" ;; esac
done
while read -r f sum; do [ "$(sha256sum "$A/$f" 2> /dev/null | cut -c1-12)" = "$sum" ] || stop "$f is not the saved one"; done < "$H/saved424.txt"
''')
assert r.count("404") == 1, [x for x in r.splitlines() if "404" in x]  # the first comment line
Path("job_read424.sh").write_text(r)
print("written;", " ".join(f"{f} {sha(f)}" for f in ("RULES.md", "tune424.py", "read424.py", "saved424.txt", "job_train424.sh", "job_cpu424.sh", "job_read424.sh")))
