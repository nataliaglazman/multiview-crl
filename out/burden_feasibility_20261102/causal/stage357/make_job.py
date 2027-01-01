"""Writes job_s357.sh from stage 347's job: its checks of the study's scripts and tables, this stage's files, stage 262's, and the saved 512-unit contrastive parts."""
import hashlib
from pathlib import Path

sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
old = Path("../stage347/job_s347.sh").read_text()
_, rest = old.split("set -uo pipefail", 1)
rest = "set -uo pipefail" + rest


def swap(a, b, n=1):
    global rest
    assert rest.count(a) == n, (a, rest.count(a))
    rest = rest.replace(a, b)


mine = [f"check $D/stage357/{f} {sha(f)}" for f in ("score357.py", "codes357.json")]
mine += [f"check $D/{f} {sha('../' + f)}" for f in ("stage262/score262.py", "stage262/dupcheck262.py", "stage244/score244.py", "stage107/adni_purepy.py")] + [f"check $A/stage262/bank.json {sha('../stage262/bank.json')}"]
swap("check $D/stage347/widths347.py", "\n".join(mine) + "\ncheck $D/stage347/widths347.py")
rest = "\n".join(x for x in rest.split("\n") if not (x.startswith("check $A/") and "_A_" in x))  # the autoencoder's saved parts are not needed
rest = rest.replace("adni/stage347", "adni/stage357").replace("WIDTH TEST", "TWONN TEST").replace("stage 347 width test", "stage 357 twonn test")
swap("export PYTHONPATH=", "export PYTHONPATH=$D/stage357:$D/stage262:$D/stage244:")
swap('want = {"widths347"', 'want = {"score357": "stage357", "score262": "stage262", "dupcheck262": "stage262", "score244": "stage244", "adni_purepy": "stage107", "widths347"')
swap('python "$D/stage347/widths347.py" files', 'python "$D/stage357/score357.py" files')
swap('mkdir -p "$O/logs" "$O/parts"\n', '''mkdir -p "$O/logs" "$O/parts"
if [ ! -s "$O/twonn.json" ]; then # part B
    python "$D/stage357/score357.py" read "$T/twonn.json" --adni "$A" > "$O/logs/twonn.log" 2>&1 && cp "$T/twonn.json" "$O/twonn.json" || stop "part B: $(tail -n 1 "$O/logs/twonn.log" | cut -c1-200)"
fi
tail -n 1 "$O/logs/twonn.log" | cut -c1-200
''')
swap('python "$D/stage347/widths347.py" bias', 'python "$D/stage357/score357.py" bias')
swap('python "$D/stage347/widths347.py" list', 'python "$D/stage357/score357.py" list')
swap('= 318 ]', '= 168 ]')
swap("xargs -P 8", "xargs -P 4")
swap("grep -v '^PART'", "grep -v -E '^(PART|READ|TWONN)'")
swap('python "$D/stage347/widths347.py" join "$O/result.json"', 'python "$D/stage357/score357.py" join "$O/bias.json"')
swap('cat "$O/result.json" "$O"/logs/*.log', 'cat "$O/twonn.json" "$O/bias.json" "$O"/logs/*.log')
swap('python "$D/stage347/widths347.py" rule "$O/result.json" --out "$O/rule.txt"', 'python "$D/stage357/score357.py" rule --twonn "$O/twonn.json" --bias "$O/bias.json" --out "$O/rule.txt"')
top = """#!/bin/bash
# Stage 357 parts B and C (rules: causal/stage357/NOTES.md): TwoNN on stage 288's saved codes, 8 to 512 units, beside stage 150's; then stage 347's bias test on stage 150's codes.
# One CPU job, nothing trained. Writes adni/stage357/: group results only; it refuses to finish if an output holds a subject ID. Always exits 0, because a non-zero
# exit makes Run:ai start the pod again; the last line says how it ended. A pod that is started again keeps the parts that are done. Made by make_job.py from stage 347's job.
#   bash out/burden_feasibility_20261102/stage357/job_s357.sh
"""
Path("job_s357.sh").write_text(top + rest)
print(rest.count("\ncheck $"), "files checked")
