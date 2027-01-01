"""Stage 348, after the result: the full tables although check 3 fails (NOTES.md, "Result"). Not the rule: a described reading.   python show348.py"""
import json
from pathlib import Path

import stable348 as O

H = Path(__file__).resolve().parent
d = json.loads((H / "out/result.json").read_text())
for k in O.SHUFFLED:
    c = d["codes"][k]
    print(k, "people shuffled, kernel, every pair:", [round(x, 3) for x in c["1-20"]["values"]], "ridge", [round(x, 3) for x in c["1-20"]["linear"]], "new people", [round(x, 3) for x in c["1-20"]["new"]],
          "unbiased CKA", [round(x, 3) for x in c["cka"]["new people, unbiased"]], "shared at .5", c["shared"]["0.5"]["kernel"])
O.NOISE = (-1.0, 0.03)
O.rule(H / "out/result.json", H / "out/shown_after_check3.txt")
