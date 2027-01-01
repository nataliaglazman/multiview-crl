"""The three tables for the figures of stages 428 and 430, from group results only (no person's value is read).   python tables.py [428[=folder with its results]] [430]
"autoencoder small" is stage 420's own scoring (same reader and people), not a new one. Results are taken from back/ unless a folder is given; the reading of each measure (row 0 of parts/*.npz: 1 - R2) and the matching of new people come from the cluster by its standard Python."""
import csv
import json
import subprocess
import sys
from pathlib import Path

C, HERE = Path(__file__).resolve().parents[2], Path(__file__).resolve().parent
ADNI = "/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni"
SEEDS = (42, 1, 2)
NAMES = json.loads((C / "stage371/measures371.json").read_text())["measures"]
MAIN, OWN = "253, families alike", "12 medial temporal measures, own parts"
ARMS = {**{f"small {c}": (428, f"n{c}") for c in (64, 128, 256, 512, 1024)}, **{f"one {c}": (428, f"s{c}") for c in (64, 128, 256, 512, 1024)}, "boxes 64": (430, "b64"), "boxes 1024": (430, "b1024"), "cells": (430, "cell"), "no average": (430, "avg"),
        "autoencoder": (428, "q512"), "autoencoder small": (420, "b")}
AWAY = r'''
import json, struct, sys, zipfile
A = sys.argv[1]
def first(path, key, columns):
    with zipfile.ZipFile(path) as z, z.open(key + ".npy") as f:
        head = f.read(10); n = struct.unpack("<H", head[8:10])[0]; about = eval(f.read(n).decode())
        assert about["descr"] == "<f8" and not about["fortran_order"] and about["shape"] == (1001, columns), about
        return struct.unpack("<%dd" % columns, f.read(8 * columns))
out = {}
for spec in sys.argv[2:]:
    if spec.startswith("bias"): continue
    stage, name = spec.split(":")
    out[spec] = first("%s/stage%s/parts/%s.npz" % (A, stage, name), "side", 265)[:253]
for s in (42, 1, 2):
    for key in ("bias", "price"): out["b:%s:%d" % (key, s)] = first("%s/stage420/bias_run/bias/b%d_0_side.npz" % (A, s), key, 253)
def curve(path):
    c = json.load(open(path)); c = c["curve"] if "curve" in c else c["history"]; c = [x for x in c if x["step"] == 20000][-1]; h = c.get("heldout", c)
    small = c.get("small", {}).get("validation", {})
    m = h.get("matched", h.get("top1")); m = m["mean"] if isinstance(m, dict) else m
    return [m, h["heldout_loss"], small.get("right")]
import glob, os
for stage in ("428", "430"):
    for f in glob.glob("%s/stage%s/curves/*.json" % (A, stage)):
        try: out["curve:%s:%s" % (stage, os.path.basename(f)[:-5])] = curve(f)
        except (IndexError, KeyError) as e: out["curve:%s:%s" % (stage, os.path.basename(f)[:-5])] = [None, None, None]
for s in (42, 1, 2):
    for k, f in (("one 512", "runs/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s%d/report.json" % s), ("autoencoder", "runs/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aerecon_scanonly_s%d/report.json" % s), ("small 512", "stage415/curves/s%d.json" % s), ("autoencoder small", "stage420/curves/auto_s%d.json" % s)):
        out["curve:%s:%d" % (k, s)] = curve(A + "/" + f)
print(json.dumps(out))
'''


def away(specs):
    p = subprocess.run(["ssh", "-o", "BatchMode=yes", "aicheadnode", "python3 - " + " ".join([ADNI, *specs])], input=AWAY, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-800:]
    return json.loads(p.stdout)


def main():
    stages = [*WHERE]
    arms = {k: v for k, v in ARMS.items() if v[0] in stages}
    part = lambda st, n, s: f"{st}:{n}{s}" if st == 420 else f"{st}:{n}x{s}"
    old = {"n512": "m", "s512": "s", "q512": "q"} if 428 in stages else {}
    got = away([part(st, n, s) for st, n in arms.values() for s in SEEDS] + [f"420:{o}{s}" for o in old.values() for s in SEEDS])
    for n, o in old.items():
        print(n, "largest distance of one measure, one copy, to stage 420's reading:", max(abs(x - y) for s in SEEDS for x, y in zip(got[f"428:{n}x{s}"], got[f"420:{o}{s}"])))
    res = {st: json.loads((WHERE[st] / "result.json").read_text()) for st in stages}
    bias = {st: json.loads((WHERE[st] / "bias.json").read_text()) for st in stages if (WHERE[st] / "bias.json").exists()}
    mean = {k: [sum(1 - got[part(st, n, s)][i] for s in SEEDS) / 3 for i in range(253)] for k, (st, n) in arms.items()}
    kinds = sorted({m["family"] for m in NAMES})
    for k, (st, n) in arms.items():  # the table's own mean must be the program's
        m = sum(sum(v for v, x in zip(mean[k], NAMES) if x["family"] == f) / sum(x["family"] == f for x in NAMES) for f in kinds) / len(kinds)
        assert abs(m - res[st]["arms"][f"{n}_side"][MAIN][0]) < 1e-9, (k, m)
    with open(HERE / "r2-sizes-2mm.csv", "w", newline="") as f:
        c = csv.writer(f)
        c.writerow(["ADNI name", "FreeSurfer name", "kind", *arms])
        c.writerows([x["name"], x["what"], x["family"], *(f"{mean[k][i]:.4f}" for k in arms)] for i, x in enumerate(NAMES))
    files = {**{f"small {c}": f"428:small_c{c}_s%d" for c in (64, 128, 256, 1024)}, **{f"one {c}": f"428:one_c{c}_s%d" for c in (64, 128, 256, 1024)}, "boxes 64": "430:64_s%d", "boxes 1024": "430:1024_s%d", "cells": "430:cell_s%d", "no average": "430:avg_s%d"}
    show = lambda x, d=4: "" if x is None else f"{x:.{d}f}"
    with open(HERE / "copies-sizes-2mm.csv", "w", newline="") as f:
        c = csv.writer(f)
        c.writerow(["arm", "seed", "R2", "bias gentler", "bias usual", "at least halved", "own parts 12", "miss of 550", "match loss", "boxes right, new people"])
        for k, (st, n) in arms.items():
            r, b = res[st]["arms"][f"{n}_side"], bias.get(st)
            for i, s in enumerate(SEEDS):
                matched, loss, right = got.get(f"curve:{files[k] % s}" if k in files else f"curve:{k}:{s}", [None] * 3)
                own = OWNS[st][n][i] if OWNS.get(st) else None
                draws = [COPY[st][f"{n}_{w}"][i] for w in ("bias", "usual")] if b else [None, None]
                auto = k.startswith("autoencoder")
                c.writerow([k, s, show(r["copies"][i]), *map(show, draws), "" if not b else b["halved, of 245"][n]["each copy"][i] if "halved, of 245" in b else HALF(got, s), show(own), "" if matched is None or auto else round((1 - matched) * 550), show(None if auto else loss), show(right)])
    with open(HERE / "tests-sizes-2mm.csv", "w", newline="") as f:
        c = csv.writer(f)
        c.writerow(["stage", "comparison", "difference", "low", "high", "copies ahead", "verdict by the rule"])
        for st in (x for x in stages if x != 420):
            words = {}
            if st == 428:
                words = {"small matches, 1,024 minus 256": res[st]["answer"], **{f"small matches minus one match, {k}": v for k, v in res[st]["at each size"].items()}}
            if st == 430:
                first, second, third = (res[st]["answers"][k] for k in res[st]["answers"]) if "answers" in res[st] else (None,) * 3
                words = {"b1024 minus b256": first, "b64 minus one": second, "b256 minus b64": second, "avg minus b256": third}
            for k, v in res[st]["gaps"].items():
                c.writerow([st, k, *(f"{x:.4f}" for x in v[MAIN]), f"{sum(x > 0 for x in v['pairs'])} of 3", words.get(k, "")])
    print("written:", ", ".join(arms))


if __name__ == "__main__":
    import numpy as np

    WHERE = {int(x.split("=")[0]): Path(x.split("=")[1]) if "=" in x else C / f"stage{x}/back" for x in [*sys.argv[1:], "420"]}
    OUT = ("ST147SV", "ST149SV", "ST148SV", "ST154SV", "ST28SA", "ST152SV", "ST153SV", "ST155SV")  # not in stage 395's list of 245
    KEPT = [i for i, x in enumerate(NAMES) if x["name"] not in OUT]
    assert len(KEPT) == 245
    HALF = lambda got, s: sum(got[f"b:bias:{s}"][i] <= got["b:price:42"][i] / 2 for i in KEPT)
    COPY = {}
    for x in WHERE:
        if (WHERE[x] / "bias_draws.npz").exists():
            with np.load(WHERE[x] / "bias_draws.npz") as d:
                at = [str(g) for g in d["groups"]].index(MAIN)
                COPY[x] = {k: d[k][:, 0, at].tolist() for k in d.files if k.endswith(("_bias", "_usual"))}
    OWNS = {}
    for x in WHERE:
        with np.load(WHERE[x] / "draws.npz") as d:
            at = [str(g) for g in d["groups"]].index(OWN)
            OWNS[x] = {k[:-5]: d[k][:, 0, at].tolist() for k in d.files if k.endswith("_side")}
    main()
