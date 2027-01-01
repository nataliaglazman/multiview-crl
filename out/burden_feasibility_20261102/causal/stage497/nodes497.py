"""Stage 497 (RULES.md): the graph with known links, its lesion node made from T1 (FreeSurfer) or from FLAIR (UC Davis). Lab PC; rows of people stay in this PC's memory (S497_PRIVATE).
  python nodes497.py people | look [jobs] | show"""
import csv
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
O = Path(os.environ.get("S497_PRIVATE", "/dev/shm/stage497_private"))
os.environ["S491_PRIVATE"] = str(O)
sys.path[:0] = [str(HERE), str(HERE.parent / "stage491")]
import new491 as N1  # noqa: E402

F1, C, SEEDS, TRIAL = N1.F1, N1.C, N1.SEEDS, bool(os.environ.get("S497_TRIAL"))
TABLE = Path("/home/ng24/projects/multiview-crl/new_data/UCD_WMH_07Dec2026.csv")
KIND = {"n": "aligned", "s": "answers", "c": "one", "e": "plain"}
NAMES = ("grey matter", "ventricle", "lesion load", "hippocampus", "entorhinal thickness", "thalamus", "frontal area")
LESION, NODES = 2, ("T1 lesions", "FLAIR lesions")
TASKS = [("true", 0, "side"), ("mixed", 42, "side")] + [(v, s, h) for h in ("side", "T1", "FLAIR") for v in KIND for s in SEEDS] + [("all c", 42, "side"), ("all n", 42, "side")]


def lesions():
    """Log lesion volume from UC Davis for each of the 982 people, less a line on log head size; nan where the scan has none."""
    F1.people()
    import adni439
    import look471 as L

    who = np.concatenate(adni439.ids()[0]).astype(str)
    with np.load(L.L / "people.npz") as d:
        who, held = who[d["rows"]], d["held"]
    with open(L.L / "anchors.csv", newline="") as f:
        scan = {r["subject"]: (r["flair_image_id"].strip().lstrip("I"), r["icv"]) for r in csv.DictReader(f)}
    volume = {}
    with open(TABLE, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            s = r["PTID"].strip()
            if s in scan and scan[s][0] and r["IMAGEUID"].strip().lstrip("I") == scan[s][0] and r["STATUS"].strip() != "BAD FLAIR" and r["TOTAL_WMH"].strip():
                volume[s] = float(r["TOTAL_WMH"])
    y = np.array([np.log(volume[s] + .1) if s in volume and scan[s][1] else np.nan for s in who])
    size = np.array([np.log(float(scan[s][1])) if s in scan and scan[s][1] else np.nan for s in who])
    fit = ~held & np.isfinite(y)
    line = np.polyfit(size[fit], y[fit], 1)
    return y - np.polyval(line, size)


def people():
    p, y = F1.people(), lesions()
    if TRIAL:  # another person's: nothing can be learned from a rehearsal
        y = y[np.random.default_rng(1).permutation(len(y))]
    keep = np.flatnonzero(np.isfinite(y))
    big, seven = F1.measures(p)
    np.savez(O / "local/lesions.npz", y=y, keep=keep)
    r = float(np.corrcoef(y[keep], big[keep, seven[LESION]])[0, 1])
    note = {"people": len(keep), "the readers are fitted on": int((~p.held[keep]).sum()), "scored": int(p.held[keep].sum()), "correlation of the two lesion measures": r}
    (O / "people.json").write_text(json.dumps(note))
    print("PEOPLE", note, flush=True)


def group(everyone):
    """The people of the test, their seven measures and the lesion volume from FLAIR, all scaled over them; rows of the codes."""
    p = F1.people()
    big, seven = F1.measures(p)
    if everyone:
        return p, big[:, seven], None, np.arange(len(big))
    with np.load(O / "local/lesions.npz") as d:
        y, keep = d["y"], d["keep"]
    at = np.full(len(big), -1)
    at[keep] = np.arange(len(keep))
    small = SimpleNamespace(y=p.y[keep], held=p.held[keep], seed=p.seed, folds=[(at[np.intersect1d(fit, keep)], at[np.intersect1d(out, keep)]) for fit, out in p.folds])
    m = np.column_stack([big[keep][:, seven], y[keep]])
    m = (m - m.mean(0)) / m.std(0)
    return small, m[:, :7], m[:, 7], keep


def one(version, seed, how):
    F1.people()  # adds the older stages' folders
    import align474 as M
    import read420 as A

    import bias304 as F

    path = O / f"parts/{version.replace(' ', '_')}_{seed}_{how}.npz"
    if path.exists():
        return
    os.sched_setaffinity(0, range(os.cpu_count()))
    p, m, flair, rows = group(version.startswith("all"))
    train, new, w, out = np.flatnonzero(~p.held), np.flatnonzero(p.held), F.weights(int(p.held.sum()), p.seed), {}
    every = m if flair is None else np.column_stack([m, flair])
    if version == "true":
        x = every[new]
    else:
        views = {"side": (0, 1), "T1": (0,), "FLAIR": (1,)}[how]
        with np.load(O / f"local/{KIND['c' if version == 'mixed' else version[-1]]}_{seed}.npz") as d:
            z = [M.scaled(c[rows], train) for c in d["clean"]]
        k = np.stack([sum(M.gram(z[v], fit) for v in views) for fit, _ in p.folds])
        if version == "mixed":
            order = np.random.default_rng(323).permutation(len(m))
            k = k[:, order][:, :, order]
        x = A.predicted(p, k, np.full(5, float(z[0].shape[1]) * len(views)), every)[new]
        out["read"] = 1 - F.unread(w, every[new], x)
    for name in NODES[:1 if flair is None else 2]:
        a, b = m.copy(), x[:, :7].copy()
        if name == "FLAIR lesions":
            a[:, LESION], b[:, LESION] = flair, x[:, 7]
        out |= {f"{name}, {k}": v for k, v in F1.graphs(a, b, p.held, 40 if TRIAL else None).items()}
    np.savez(path.with_name(f".{path.name}"), **out)
    os.replace(path.with_name(f".{path.name}"), path)
    print("LOOKED", version, seed, how, flush=True)


def look(jobs):
    from joblib import Parallel, delayed

    import nodes497 as me

    (O / "parts").mkdir(exist_ok=True)
    Parallel(n_jobs=jobs)(delayed(me.one)(*t) for t in TASKS)
    print("LOOK DONE", len(TASKS), flush=True)


def draws(x):
    pick = np.random.default_rng([406, len(x)]).integers(0, len(x), (x.shape[1] - 1, len(x)))
    d = x[:, 1:][pick, np.arange(x.shape[1] - 1)[:, None]].mean(1)
    return [float(x[:, 0].mean()), *(float(q) for q in np.percentile(d, [2.5, 97.5])), x[:, 0].tolist()]


def word1(v):
    return "BETTER GRAPH" if v[0] >= .05 and v[1] > 0 else "WORSE GRAPH" if v[0] <= -.05 and v[2] < 0 else "NO CLEAR DIFFERENCE"


def word2(v):
    return "SHARED INFORMATION IS LEFT OUT" if v[0] >= .03 and v[1] > 0 else "NOT SHOWN" if v[2] < .03 else "CAN'T TELL"


def show():
    F1.people()
    import answer489 as A9

    part = lambda v, s, h, k: np.load(O / f"parts/{v.replace(' ', '_')}_{s}_{h}.npz")[k]
    get = lambda v, h, k: np.stack([part(v, s, h, k) for s in SEEDS])
    ends = lambda x: [float(q) for q in A9.ends(x)[:3]] + [x[:, 0].tolist()]
    note = json.loads((O / "people.json").read_text())
    known = json.loads((HERE.parent / "stage495/known.json").read_text())["F1"]
    far = {f"all people, {v}": abs(float(part(f"all {v}", 42, "side", "T1 lesions, score")[0]) - known[v][0]) for v in "cn"}
    ok = max(far.values()) <= .005 and note["correlation of the two lesion measures"] > .4
    gaps = {f"{a} - {b}, {h}, {q}": ends(get(a, h, f"{q}, score") - get(b, h, f"{q}, score")) for q in NODES for a, b in (("n", "c"), ("s", "c"), ("n", "e"), ("s", "e"), ("c", "e")) for h in ("side", "T1", "FLAIR")}
    reads = {f"{a} - {b}, {h}, {q}": draws(get(a, h, "read")[:, :, i] - get(b, h, "read")[:, :, i]) for q, i in zip(NODES, (LESION, 7)) for a, b in (("n", "c"), ("s", "c"), ("n", "e"), ("c", "e")) for h in ("side", "T1", "FLAIR")}
    words = {"1": word1(gaps["n - c, side, FLAIR lesions"]), "2": word2(reads["n - c, T1, FLAIR lesions"])}
    rows = {v: {q: {h: {"F1": ends(get(v, h, f"{q}, score")), "lesion links found": float(get(v, h, f"{q}, found")[:, 0, LESION].mean()), "found, each node": get(v, h, f"{q}, found")[:, 0].mean(0).tolist(),
                        "lesions read": float(get(v, h, "read")[:, 0, LESION if q == NODES[0] else 7].mean())} for h in ("side", "T1", "FLAIR")} for q in NODES} for v in KIND}
    true = {q: {"measured values": float(part("true", 0, "side", f"{q}, score")[0]), "shuffled people": float(part("mixed", 42, "side", f"{q}, score")[0])} for q in NODES}
    (O / "answer.json").write_text(json.dumps({"people": note, "gates 1 and 2": {"ok": ok, "distances": far}, "words": words, "graph gaps": gaps, "lesion reading gaps": reads, "versions": rows, "checks": true}, indent=1))
    f = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}] ({', '.join(f'{x:+.3f}' for x in v[3])})"
    L = [f"GATES 1 AND 2 {'PASS' if ok else 'FAIL'}: {json.dumps({k: round(v, 4) for k, v in far.items()})}; {json.dumps(note)}"]
    if ok:
        L += ["", f"1: {words['1']}: {f(gaps['n - c, side, FLAIR lesions'])}; with the T1 lesion node, same people: {f(gaps['n - c, side, T1 lesions'])}", f"2: {words['2']}: {f(reads['n - c, T1, FLAIR lesions'])}", "", "graph gaps"] + [f"  {k}: {f(v)}" for k, v in gaps.items()]
        L += ["lesion reading gaps"] + [f"  {k}: {f(v)}" for k, v in reads.items()] + ["", "checks: " + json.dumps(true), "", "version, node | F1 both, T1, FLAIR | lesion links found | lesions read"]
        L += [f"  {v}, {q} | " + " | ".join(", ".join(f"{(r[h][k][0] if k == 'F1' else r[h][k]):.3f}" for h in ("side", "T1", "FLAIR")) for k in ("F1", "lesion links found", "lesions read")) for v, z in rows.items() for q, r in z.items()]
    (O / "answer.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    import nodes497 as me

    a = sys.argv[1:]
    {"people": me.people, "look": lambda: me.look(int((a[1:] or [8])[0])), "show": me.show}[a[0]]()
