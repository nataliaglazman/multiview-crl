"""Writes stage 464's ADNI scoring job from stage 427's: another reader, other saved inputs. (job_train464.sh is written by hand from stage 421's; the AMIGO jobs by stage 463's make_jobs463.py.)   python make_jobs464.py"""
import hashlib
import re

sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:12]
L = open("../stage427/job_score427.sh").read().splitlines(True)
mine = [i for i, x in enumerate(L) if x.startswith("check $H/")]
gone = lambda x: x.startswith("check $A/stage421/") and "/bias_run/" not in x
saved = open("saved_adni.txt").read().splitlines(True)
out = [x for i, x in enumerate(L) if i not in mine and not gone(x)]
at = max(i for i, x in enumerate(out) if x.startswith("check ")) + 1
out[at:at] = saved + [f"check $H/{f} {sha(f)}\n" for f in ("NOTES.md", "read464.py")]
keep = lambda x: x.startswith("check $A/")
t = "".join(x if keep(x) else x.replace("tage 427", "tage 464").replace("stage427", "stage464").replace("read427", "read464").replace("stage 428's make_score428.py", "make_jobs464.py") for x in out)
for old, new, k in (("O=$D/adni/stage464 ", "O=$D/adni/stage464/adni_read ", 1), ('[ -e "$O/DONE_s$s" ]', '[ -e "$A/stage464/DONE_s$s" ]', 1), ("adni/stage464 on the cluster", "adni/stage464/adni_read on the cluster", 1)):
    assert t.count(old) == k, (old, t.count(old))
    t = t.replace(old, new)
assert not [x for x in t.splitlines() if re.search("(tage|read) ?427", x) and not x.startswith("check $A/stage427/")]
open("job_adni464.sh", "w").write(t)
print("written", t.count("\ncheck "), "checks")
