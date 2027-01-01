"""Stage 353: writes job_score353.sh from stage 344's job: the same checks, this stage's files, the saved parts it reads, its parts and its recount.

  python make_score353.py SAVED     (the first 12 characters of the sha256 of stage 344's saved parts, read in the job's order)
"""
import hashlib
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
sha = lambda f: hashlib.sha256((H / f).read_bytes()).hexdigest()[:12]
source = H.parent / "stage344/job_score344.sh"
text = source.read_text()
SAVED = '''saved=$(for k in Se Qe; do for h in T1 FLAIR side; do for i in 0 1 2 3 4 5; do echo "$A/stage344/parts/bias_${k}_${h}_${i}of6.npz"; done; done; for h in T1 FLAIR both; do echo "$A/stage344/parts/graph_${k}_${h}_0of1.npz"; done; done)
[ "$(cat $saved 2> /dev/null | sha256sum | cut -c1-12)" = "%s" ] || stop "stage 344's saved parts are not the checked ones"
''' % sys.argv[1]


def change(old, new, times=1):
    global text
    assert text.count(old) == times, (old, text.count(old))
    text = text.replace(old, new)


text = """#!/bin/bash
# Stage 353 (rules: causal/stage353/NOTES.md): reading, bias and causal graphs of the tuned autoencoder against stage 344's contrastive model and autoencoder. One CPU job, nothing
# trained; written by make_score353.py from stage 344's job. Writes adni/stage353/: group results only; it refuses to finish if an output holds a subject ID. Always exits 0; the
# last line says how it ended. A pod that is started again keeps the parts that are done.   bash out/burden_feasibility_20261102/stage353/job_score353.sh
""" + text[text.index("set -uo pipefail"):]
change("O=$D/adni/stage344", "O=$D/adni/stage353")
change("FAIR PAIR FAILED", "TUNED PAIR FAILED")
change("FAIR PAIR DONE", "TUNED PAIR DONE")
line = next(x for x in text.splitlines() if x.startswith("check $D/stage344/recount344.py "))
change(line, "\n".join([line, f"check $D/stage353/fair353.py {sha('fair353.py')}", f"check $D/stage353/recount353.py {sha('recount353.py')}", "check $A/stage344/result.json f5c39b6f6dcd"]))
old = text[text.index("saved=$("): text.index("export PYTHONPATH=")]
change(old, SAVED)
change("export PYTHONPATH=$D/stage344:", "export PYTHONPATH=$D/stage353:$D/stage344:")
change("stage 344 fair pair on", "stage 353 tuned pair on")
change("{'fair344': 'stage344',", "{'fair353': 'stage353', 'recount344': 'stage344', 'fair344': 'stage344',")
for cmd in ("files", '"$1"', "list", "join", "rule"):
    change(f'"$D/stage344/fair344.py" {cmd}', f'"$D/stage353/fair353.py" {cmd}')
change("= 158 ]", "= 74 ]")
change('"$D/stage344/recount344.py" "$O/result.json"', '"$D/stage353/recount353.py" "$O/result.json" --rule "$O/rule.txt"')
assert "one339.py\"" not in text and 'fair344.py"' not in text and "stage328/parts" not in text.split("\npython - ")[0].replace("$D/stage328:", "")
(H / "job_score353.sh").write_text(text)
print("job_score353.sh:", text.count("\ncheck "), "files checked")
