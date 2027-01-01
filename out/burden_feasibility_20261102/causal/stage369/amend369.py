"""Stage 369: AMENDMENT.md read from result.json, written before any real number was opened.   python amend369.py out/result.json out/count.txt"""
import json
import sys
from pathlib import Path

import hip369 as H

d, count = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]).read_text()
ch = list(H.checks(d).values()) + ["CHECK 7 passes" in count]
print("checks 1, 2, 3, 4, 5, 7:", ["passes" if v else "FAILS" for v in ch])
only4 = not ch[3] and all(v for i, v in enumerate(ch) if i != 3)
print("the rule that counts:", "the frozen one" if all(ch) else "the amendment (question 2 from d over everyone)" if only4 else "NONE: no verdict")
if all(ch) or only4:
    print("question 1:", H.question1(d))
for c in H.DECIDE:
    x = [H.of_code(d, g, c) for g in H.MAIN]
    share = [q["reading"][0] / q["copy"][0] for q in x]
    if not all(q["copy"][1] > 0 for q in x):
        word = "NO VERDICT: the noisy copy's d is not clear"
    elif all(s < 0.5 and q["gap"][1] > 0 for s, q in zip(share, x)):
        word = "NOT HELD"
    else:
        word = "HELD BUT BURIED" if all(s >= 0.9 for s in share) else "PARTLY"
    print(f"{c}: d of the reading as a share of the noisy copy's {share[0]:.3f} {share[1]:.3f}; by the amendment {word}; by the frozen rule {H.question2(d, c)}")
