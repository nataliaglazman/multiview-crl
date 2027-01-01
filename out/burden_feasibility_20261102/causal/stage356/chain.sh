#!/bin/bash
# Test 1: started right after the checks were submitted, on the lab PC. It waits until wait.sh has brought the checks back and writes
# the counts and the checks' numbers into NOTES.md, before any score is read. If the checks passed and the counts look as expected, it
# submits the scoring step, which the user approved in advance (26 December 2026, 11:31 GMT). Otherwise it stops there.
#   bash chain.sh
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-/home/ng24/miniconda3/envs/monai_env/bin/python}
say() { echo "$(date '+%F %T') $*"; }
until grep -qE 'copied back|NO CHANGE' wait_checks.log 2> /dev/null; do sleep "${POLL:-20}"; done
grep -q 'copied back' wait_checks.log || { say "STOPPED: $(tail -n 1 wait_checks.log)"; exit 1; }
[ -s out/checks.json ] || { say "STOPPED: the checks did not finish: $(grep 'TEST 1 FAILED' wait_checks.log | tail -n 1)"; exit 1; }
"$PY" - <<'END' || { say "STOPPED: no score was read"; exit 1; }
import json
import sys
import time
from pathlib import Path

LEAST = 600  # with far fewer people than stage 320's 701, something went wrong with the tables, and a person should look first
c, k = json.loads(Path("out/checks.json").read_text()), json.loads(Path("out/counts.json").read_text())["counts"]
odd = []
if not c["passed"]:
    odd.append("a check failed")
if k["question 1: cognition"] < LEAST:
    odd.append(f"only {k['question 1: cognition']} people in question 1")
if k["short-list measures missing from the table"]:
    odd.append("a measure of the short list is missing")
found = ", ".join(f"{float(s):.0%}: {n}" for s, n in c["planted_found"].items())
lines = ["", f"## Counted before any score was read ({time.strftime('%d %b %Y %H:%M')})", "", *(f"- {a}: {b}" for a, b in k.items()), "",
         f"Checks 2 and 3 used the {c['people of question 1']} people of question 1. With nothing planted: {c['false_alarms']} yeses in "
         f"{c['studies']} (at most 16). Planted extras found in {c['studies']}: {found}. "
         + (f"The smallest size found at least 160 times: {c['smallest_seen']:.0%}. " if c["smallest_seen"] else "No size was found 160 times. ")
         + ("The checks PASSED." if c["passed"] else "The checks FAILED."),
         "", "Next: " + ("stopped, " + " and ".join(odd) if odd else "the scoring step is submitted."), ""]
with open("NOTES.md", "a") as f:
    f.write("\n".join(lines))
print("\n".join(lines))
sys.exit(1 if odd else 0)
END
bash submit.sh score go || { say "STOPPED: the scoring step was not submitted"; exit 1; }
until grep -qE 'copied back|NO CHANGE' wait_score.log 2> /dev/null; do sleep "${POLL:-20}"; done
say "the scoring step ended: $(grep 'TEST 1' wait_score.log | tail -n 1)"
