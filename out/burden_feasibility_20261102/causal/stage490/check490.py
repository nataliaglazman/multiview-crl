"""Stage 490, ADDED AFTER READING: extra490.py's comparison again with the second program (own pairing, plain ridge), seed 42 of all four networks -> check.json.   python check490.py"""
import json

from joblib import Parallel, delayed

import recount490 as Q

if __name__ == "__main__":
    nets = [("one", 42), ("detail", 42), ("agnostic", 42), ("aligned", 42)]
    Parallel(n_jobs=4)(delayed(Q.one)(n) for n in nets if not (Q.O / f"again/{n[0]}_{n[1]}.json").exists())
    r = {k: json.loads((Q.O / f"again/{k}_{s}.json").read_text()) for k, s in nets}
    usual = r["one"]["own parts, whole and agreeing"][0]
    out = {k: {"whole and agreeing, FLAIR": v["own parts, whole and agreeing"], "agreeing part against the usual whole code": v["own parts, whole and agreeing"][1] / usual - 1, "shared, low and high guess": [v["low guess"], v["high guess"]], "agreeing pairs": v["agreeing pairs"]} for k, v in r.items()}
    (Q.O / "check.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out.items():
        print(k, {a: [round(x, 3) for x in b] if isinstance(b, list) else round(b, 3) for a, b in v.items()})
