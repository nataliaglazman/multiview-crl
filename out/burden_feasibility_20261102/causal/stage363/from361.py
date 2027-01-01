"""Stage 363's job, submit and watch scripts, made from stage 361's. Run in causal/stage363."""
import hashlib
import re
from pathlib import Path

of = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()[:12]  # noqa: E731


def change(text, pairs):
    for a, b in pairs:
        assert a in text, a
        text = text.replace(a, b)
    return text


old = {f: Path("../stage361", f).read_text() for f in ("job_groups.sh", "submit361.sh", "wait361.sh")}
old["job_groups.sh"] = re.sub(r"# Stage 361, one CPU job.*?anew unless the report is\n# there\. ", "# Stage 363, one CPU job (rules: causal/stage363/NOTES.md): is the scanner why p-tau217's place gets unclear in stage 361? A few minutes; a pod\n"
                              "# that starts again begins anew unless the report is there. ", old["job_groups.sh"], flags=re.S)
Path("job_scanner.sh").write_text(change(old["job_groups.sh"], [
    ("adni/stage361", "adni/stage363"), ("stage361/job_groups.sh", "stage363/job_scanner.sh"), ("S=$D/stage361/groups361.py", "S=$D/stage363/scanner363.py"), ("stage 361 on", "stage 363 on"),
    ("for pair in ", f"for pair in stage363/scanner363.py:{of('scanner363.py')} adni/stage361/score.json:7ee0d0025509 "), ("PYTHONPATH=$D/stage361", "PYTHONPATH=$D/stage363:$D/stage361"),
    ('rules "$O/score.json" --homes "$KEY" --summary', 'rules "$O/score.json" --summary'), ('grep -qs \'^SCORE\' "$L"', 'grep -qs \'^SCORE\' "$L" && grep -q \'^GATE .*True\' "$L"'),
    ('grep -q \'^SCORE\' "$L" ||', 'grep -q \'^GATE .*True\' "$L" && grep -q \'^SCORE\' "$L" ||')]))
Path("submit363.sh").write_text(change(old["submit361.sh"], [
    ("NAME=burden-s361", "NAME=burden-s363"), ('FILES="group_regions.py groups361.py job_groups.sh"', 'FILES="scanner363.py job_scanner.sh"'), ("for f in group_regions.py groups361.py;", "for f in scanner363.py;"),
    ("$S/job_groups.sh", "$S/job_scanner.sh"), ("job_groups.sh names", "job_scanner.sh names"), ('"adni/stage225/score.json:', '"adni/stage361/score.json:$S/../stage361/score.json" "adni/stage225/score.json:'),
    ("grep -v '^stage361/'", "grep -vE '^stage363/|^stage361/score'"), ("stage361/$f:", "stage363/$f:"), ("# Stage 361:", "# Stage 363:"), ("submit361.sh [go]", "submit363.sh [go]"), ("logs/stage361", "logs/stage363"),
    ("$R/adni/stage361 $R/stage361 2>", "$R/adni/stage363 $R/stage363 2>"), ("die \"stage 361", "die \"stage 363"), ("$D/stage361/job_groups.sh", "$D/stage363/job_scanner.sh"),
    ("mkdir -p $R/stage361", "mkdir -p $R/stage363"), ("$HOST:$R/stage361/", "$HOST:$R/stage363/"), ("cd $R/stage361 &&", "cd $R/stage363 &&")]))
Path("wait363.sh").write_text(change(old["wait361.sh"], [
    ('groups361.py rules score.json --homes "${S361_KEY:-$S/../stage320/homes.json}"', "scanner363.py rules score.json"), ("${S361_CODE:-$S/../stage320:$S/../stage322}", "${S361_CODE:-$S/../stage320:$S/../stage322:$S/../stage361}"),
    ("361_", "363_"), ("wait361", "wait363"), ("tage361", "tage363"), ("tage 361", "tage 363")]).replace("S/../stage363", "S/../stage361"))
for f in ("scanner363.py", "job_scanner.sh", "submit363.sh", "wait363.sh"):
    print(of(f), f)
