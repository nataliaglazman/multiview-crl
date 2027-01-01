"""Writes the second scoring job from the first.   python make_job.py"""
import hashlib

sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:12]
t = open("../job_score431.sh").read()
i = t.index("check $H/NOTES.md"); j = t.index('mkdir -p "$O/logs"')
t = t[:i] + open("layer_checks.txt").read() + "".join(f"check $H/{f} {sha(f)}\n" for f in ("NOTES_second.md", "score431.py", "recount431.py")) + t[j:]
for a, b in (("O=$D/adni/stage431 H=$D/stage431", "O=$D/adni/stage431b H=$D/stage431b"), ("'score431': 'stage431'", "'score431': 'stage431b'"), ('sha256sum "$H/NOTES.md"', 'sha256sum "$H/NOTES_second.md"'), ("stage 431 scoring", "stage 431 second scoring"),
             ("Stage 431 (rules: causal/stage431/NOTES.md)", "Stage 431, second scoring (causal/stage431/NOTES.md and second/NOTES_second.md)"), ("adni/stage431 on", "adni/stage431b on"), ("written by make_jobs431.py", "written by second/make_job.py"),
             ('|| stop "no folder"\n', '|| stop "no folder"\n[ -e "$O/layers" ] || ln -s ../stage431/layers "$O/layers" || stop "no layers"\n'), ('"$O/report.json" 2>', '"$A/stage431/report.json" 2>'), ('"$O"/{gate,result,report}.json', '"$O"/{gate,result}.json')):
    assert t.count(a) == 1, (a, t.count(a))
    t = t.replace(a, b)
open("job_score431.sh", "w").write(t)
