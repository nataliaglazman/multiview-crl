"""Stage 486 (RULES.md), part 2: stage 484's tests on the new network and on its answers, with stage 484's own functions, scans and draws. Lab PC; codes stay in memory, only group results are written.
  python rescan486.py gate    only the two networks of stage 484, against its saved results
  python rescan486.py run     all four -> rescan.json, rescan.txt"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage484"))
import analysis484 as A
import repeat484 as B

WEIGHTS = Path("/data/natalia/stage486")
NEW = "067ace3d3d07ca268f5895afb457d310e3bbf6c1fa792a69cb5abac682eff77c"
OLD = ("original", "agnostic")
NAMES = {"original": "usual (333)", "agnostic": "agnostic (476)", "aligned": "new network (481)", "answers": "its answers"}
PAIRS = {"4a. new network minus agnostic": ("agnostic", "aligned"), "4b. new network minus usual": ("original", "aligned"), "4c. answers minus the new network's code": ("aligned", "answers"), "described: answers minus usual": ("original", "answers"), "described: answers minus agnostic": ("agnostic", "answers")}
CONDITIONS = {"repeat": "another visit, same scanner", "scanner": "another scanner", "motion": "strong movement", "less_motion": "slight movement"}


# --- codes, in memory --------------------------------------------------------------------------------------------------


def training_codes(path):
    """Codes of the training people whose scans are here, (2, people, 512): only their mean and spread are used."""
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    people, ix, _ = A.scans.scans()
    ix = ix[~people["held"].astype(bool)]
    A.require(len(ix) == 710, f"{len(ix)} training people")
    out = []
    with torch.inference_mode():
        for view in A.VIEWS:
            net, bank = A.network(state["model"], view).cuda(), np.load(A.scans.L / f"scan_{view}.npy", mmap_mode="r")
            out.append(np.concatenate([net(torch.as_tensor(bank[ix[i:i + 16]].astype(np.float32)).cuda()[:, None]).cpu().numpy() for i in range(0, len(ix), 16)]))
    return np.stack(out).astype(float), {k: state["small"][f"say.0.{k}"].double().numpy() for k in ("weight", "bias")}


def answers(x, train, layer):
    """One scan type's codes -> answers: scaled as in training, over the training people; then the study's fixed turn."""
    k = len(layer["weight"])
    said = (x - train.mean(0)) / (train.std(0, ddof=1) + 1e-6) @ layer["weight"].T + layer["bias"]
    return said @ np.linalg.qr(np.random.default_rng(398).standard_normal((k, k)))[0]


def everything(which):
    """{network: (clean, changed: (2 scan types, 272, numbers); repeats: a scan type each)}, public scans, the changes of contrast."""
    clean, changed, repeats, public, power = A.encode(WEIGHTS / "agnostic_42.pt", "cuda")
    got = {n: (clean[i], changed[i], [r[i] for r in repeats]) for i, n in enumerate(OLD)}
    if which == "run":
        A.CHECKSUMS = (A.CHECKSUMS[0], NEW)
        c, h, r, _, p = A.encode(WEIGHTS / "aligned_42.pt", "cuda")
        A.require(np.abs(c[0] - clean[0]).max() < 1e-4 * np.abs(clean[0]).max() and np.array_equal(p, power), "the usual network gives other codes the second time")
        got["aligned"] = c[1], h[1], [x[1] for x in r]
        train, layer = training_codes(WEIGHTS / "aligned_42.pt")
        f = lambda both: [answers(x, train[v], layer) for v, x in enumerate(both)]
        got["answers"] = np.stack(f(c[1])), np.stack(f(h[1])), f([x[1] for x in r])
    return got, public, power


# --- stage 484's measures, one network at a time ------------------------------------------------------------------------


def measure(clean, changed, repeats, public, power):
    far, told, contrast, spread = {}, {}, {}, {}
    rng = np.random.default_rng(1484)
    halves = [rng.permutation(clean.shape[1])[:clean.shape[1] // 2] for _ in range(100)]
    for v, view in enumerate(A.VIEWS):
        ref = clean[v]
        for c, (idx, controls, task) in A.grouping(public, view).items():
            for k, x in A.shifts(repeats[v], ref, idx, controls).items():
                far.setdefault(c, {}).setdefault(k, []).append(x)
            if task is not None:
                told.setdefault(c, {})[view] = A.decode(repeats[v][task] / ref.std(0))
        contrast[view] = {"shift": (((changed[v] - ref) / ref.std(0)) ** 2).mean(1) / 2, "told": A.brightness(changed[v], power[v])}
        spread[view] = {**A.spectrum(A.scaled(ref)), "halves": np.array([A.spectrum(A.scaled(ref[q]))["bits"] for q in halves])}
    extra = {k: x[:, 0] for k, x in B.changes(public, [r[None] for r in repeats], clean[None]).items()}   # (total, together, opposite) x volunteers
    far = {c: {k: np.mean(x, 0) for k, x in q.items()} for c, q in far.items()}
    for c in ("scanner", "repeat"):   # gate 4: the same shifts, worked out the second way
        A.require(abs(extra[c][0].mean() - far[c]["standard"].mean()) < 1e-6, f"{c}: two ways differ")
    return {"far": far, "told": told, "contrast": contrast, "spread": spread, "extra": extra, "alike": float((A.scaled(clean[0]) * A.scaled(clean[1])).mean())}


def beside(x, y):
    """y minus x, the same volunteers: [value, low, high], and stage 484's word."""
    out = {}
    for c in CONDITIONS:
        p = {k: A.paired(np.stack([x["far"][c][k], y["far"][c][k]])) for k in ("standard", "raw", "cohort")}
        (_, lo, hi), more = p["standard"]["delta"], [p[k]["delta"][0] for k in ("raw", "cohort")]
        out[c] = {"word": "HIGHER" if lo > 0 and min(more) > 0 else "LOWER" if hi < 0 and max(more) < 0 else "UNRESOLVED", **{k: q["delta"] for k, q in p.items()}, "people": p["standard"]["n"]}
    out["extra from another scanner, same nine"] = A.paired(np.stack([x["extra"]["excess_same_nine"][0], y["extra"]["excess_same_nine"][0]]))["delta"]
    out["contrast"] = {v: A.paired(np.stack([x["contrast"][v]["shift"], y["contrast"][v]["shift"]]))["delta"] for v in A.VIEWS}
    out["told"] = {c: {v: A.paired(np.stack([x["told"][c][v], y["told"][c][v]]))["delta"] for v in x["told"][c]} for c in x["told"]}
    out["wider in halves, of 100"] = {v: int((y["spread"][v]["halves"] > x["spread"][v]["halves"]).sum()) for v in A.VIEWS}
    return out


def gate(got):
    """Usual and agnostic against what stage 484 saved; the largest distance."""
    r, s = (json.loads((HERE.parent / f"stage484/{f}.json").read_text()) for f in ("results", "repeat"))
    pair, far = beside(*(got[n] for n in OLD)), []
    for c in CONDITIONS:
        far += [np.abs(np.subtract(pair[c][k], r["conditions"][c][k]["delta"])).max() for k in ("standard", "raw", "cohort")]
        far += [abs(got[n]["far"][c][k].mean() - r["conditions"][c][k][n][0]) for n in OLD for k in ("standard", "raw", "cohort")]
        A.require(pair[c]["word"].lower() == r["conditions"][c]["direction"], f"{c}: another word than stage 484's")
    far += [np.abs(np.subtract(pair["extra from another scanner, same nine"], s["excess_same_nine"]["total"]["delta"])).max()]
    for v in A.VIEWS:
        far += [np.abs(np.subtract(pair["contrast"][v], r["contrast"][v]["shift"]["delta"])).max()]
        far += [abs(got[n]["contrast"][v]["told"] - r["contrast"][v]["power_r2"][n]) for n in OLD]
        far += [abs(got[n]["spread"][v]["bits"] - r["entropy"][v][n]["spectrum"]["bits"]) for n in OLD]
        A.require(pair["wider in halves, of 100"][v] == r["entropy"][v]["half_wins"], "another count of halves")
    far += [abs(got[n]["told"][c][v].mean() - r["decoding"][c][v][n][0]) for n in OLD for c in r["decoding"] for v in r["decoding"][c]]
    far += [abs(got[n]["alike"] - r["correlation"][n]) for n in OLD]
    A.require(max(far) <= 1e-4, f"stage 484 comes out differently: {max(far):.1e}")
    return float(max(far))


# --- tables -----------------------------------------------------------------------------------------------------------

g = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"


def main(which):
    got, public, power = everything(which)
    m = {n: measure(*x, public, power) for n, x in got.items()}
    worst = gate(m)
    print(f"gate 4: stage 484 comes back, {worst:.1e} apart", flush=True)
    if which == "gate":
        return
    there = json.loads((HERE / "back/made.json").read_text())["mean correlation number by number"]["new"]
    A.require(abs(there - m["aligned"]["alike"]) <= .002, f"the new network's codes: {m['aligned']['alike']:.4f} here, {there:.4f} on the cluster")
    rows = {f"moves for {q}": lambda x, c=c: x["far"][c]["standard"].mean() for c, q in CONDITIONS.items()}
    rows |= {"extra from another scanner, same nine": lambda x: x["extra"]["excess_same_nine"][0].mean()}
    for v in A.VIEWS:
        rows |= {f"moves for a small change of contrast, {v}": lambda x, v=v: x["contrast"][v]["shift"].mean(), f"contrast told (R2), {v}": lambda x, v=v: x["contrast"][v]["told"], f"directions it spreads over, {v}": lambda x, v=v: x["spread"][v]["effective_rank"]}
        rows |= {f"scanner told among four, {v}": lambda x, v=v: x["told"]["scanner"][v].mean()}
    rows |= {"strong movement told, t1": lambda x: x["told"]["motion"]["t1"].mean(), "mean correlation number by number": lambda x: x["alike"]}
    values = {k: {n: float(f(x)) for n, x in m.items()} for k, f in rows.items()}
    pairs = {k: beside(m[x], m[y]) for k, (x, y) in PAIRS.items()}
    lines = ["measure | " + " | ".join(NAMES[n] for n in m)] + [f"{k} | " + " | ".join(f"{q:.1f}" if "directions" in k else f"{q:.4f}" for q in v.values()) for k, v in values.items()]
    for k, p in pairs.items():
        lines += ["", k] + [f"  {q} ({p[c]['people']}): {p[c]['word']}, {g(p[c]['standard'])}; other scalings {p[c]['raw'][0]:+.4f}, {p[c]['cohort'][0]:+.4f}" for c, q in CONDITIONS.items()]
        lines += [f"  extra from another scanner, same nine: {g(p['extra from another scanner, same nine'])}", "  small change of contrast: " + "; ".join(f"{v} {g(x)}" for v, x in p["contrast"].items()),
                  "  spreads wider in halves, of 100: " + ", ".join(f"{v} {x}" for v, x in p["wider in halves, of 100"].items())]
    lines += ["", f"gate 4: stage 484 comes back, {worst:.1e} apart; the new network's mean correlation {m['aligned']['alike']:.4f} here, {there:.4f} on the cluster"]
    (HERE / "rescan.json").write_text(json.dumps({"values": values, "pairs": pairs, "gate 4": worst}, indent=1, allow_nan=False) + "\n")
    (HERE / "rescan.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), "\nRESCAN DONE", flush=True)


if __name__ == "__main__":
    main({"gate": "gate", "run": "run"}[sys.argv[1]])
