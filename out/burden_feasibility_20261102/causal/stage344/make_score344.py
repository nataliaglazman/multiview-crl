"""Stage 344: writes job_score344.sh from stage 339's job: the same checks (helper files, tables, people), this stage's files, the saved parts it reads, the parts and the recount.

  python make_score344.py SAVED     (the first 12 characters of the saved parts' sha256, read in the job's order)
"""
import hashlib
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
sha = lambda f: hashlib.sha256((H / f).read_bytes()).hexdigest()[:12]
text = (H.parent / "stage339/job_s339.sh").read_text()
SAVED = '''saved=$(for k in R1 P1 P1t; do for h in T1 FLAIR side; do for i in 0 1 2 3 4 5; do echo "$A/stage328/parts/bias_${k}_${h}_${i}of6.npz"; done; done; for h in T1 FLAIR both; do echo "$A/stage339/parts/graph_${k}_${h}_0of1.npz"; done; done)
[ "$(cat $saved 2> /dev/null | sha256sum | cut -c1-12)" = "%s" ] || stop "the saved parts are not the checked ones"
''' % sys.argv[1]


def change(old, new, times=1):
    global text
    assert text.count(old) == times, (old, text.count(old))
    text = text.replace(old, new)


head = text.index("set -uo pipefail")
text = f"""#!/bin/bash
# Stage 344 (rules: causal/stage344/NOTES.md): reading, bias and causal graphs of contrastive and autoencoder at 2 mm and 1 mm. One CPU job, nothing trained; written by
# make_score344.py from stage 339's job. Writes adni/stage344/: group results only; it refuses to finish if an output holds a subject ID. Always exits 0, because a
# non-zero exit makes Run:ai start the pod again; the last line says how it ended. A pod that is started again keeps the parts that are done.
#   bash out/burden_feasibility_20261102/stage344/job_score344.sh
""" + text[head:]
change("O=$D/adni/stage339", "O=$D/adni/stage344")
change("ONE-MM TEST FAILED", "FAIR PAIR FAILED")
change("ONE-MM TEST DONE", "FAIR PAIR DONE")
line = next(x for x in text.splitlines() if x.startswith("check $D/stage339/one339.py "))
change(line, "\n".join([line, f"check $D/stage344/fair344.py {sha('fair344.py')}", f"check $D/stage344/recount344.py {sha('recount344.py')}"]))
change("export PYTHONPATH=$D/stage339:", SAVED + "export PYTHONPATH=$D/stage344:$D/stage339:")
change("stage 339 one-mm test on", "stage 344 fair pair on")
change("{'one339': 'stage339',", "{'fair344': 'stage344', 'one339': 'stage339',")
change('"$D/stage339/one339.py" files', '"$D/stage344/fair344.py" files')
change('"$D/stage339/one339.py" "$1"', '"$D/stage344/fair344.py" "$1"')
change('"$D/stage339/one339.py" list', '"$D/stage344/fair344.py" list')
change("= 68 ]", "= 158 ]")
change('"$D/stage339/one339.py" join', '"$D/stage344/fair344.py" join')
rule = next(x for x in text.splitlines() if '"$D/stage339/one339.py" rule' in x)
change(rule, rule.replace("stage339/one339.py", "stage344/fair344.py") + """
python "$D/stage344/recount344.py" "$O/result.json" --adni "$A" --parts "$O/parts" --gentle "a tenth" 2>&1 | tee "$O/logs/recount.log"
grep -q '^RECOUNT AGREES' "$O/logs/recount.log" || stop "the recount disagrees\"""")
assert "one339.py\"" not in text and text.count("stage339") == text.count("$A/stage339/parts") + 3, text.count("stage339")
(H / "job_score344.sh").write_text(text)
print("job_score344.sh:", text.count("\ncheck "), "files checked")
