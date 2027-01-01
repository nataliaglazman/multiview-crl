"""Stage 477 (RULES.md): is the implanted amount's own part back? Stage 364's reader, people and resamples, on the new runs. Group results only.
  python read477.py read TAG O --adni A      every saved step of a new run, the last step of a known one -> O/parts/TAG.npz; prints no reading
  python read477.py look O --adni A          the early look at C1, and only that: seeds 2 and 3 are trained if it reads at least .30 from both scans -> O/look.txt: GO ON or STOP
  python read477.py rule OUT.json O --adni A the checks, then the words
TAG: A1 A2 A3 B1 B2 B3 C1 C2 C3 D1; U1 U2 U3: stage 364's usual networks; NA42 NA1 NA2, NB42 NB1 NB2, ND42: networks with the tasks of A, B and D trained on scans without spots."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

import words477 as W

EVERY, LAST, VIEWS, SPLITS, SEED, DRAWS, UNITS = int(os.environ.get("S477_EVERY", 2000)), int(os.environ.get("S477_STEPS", 20000)), ("t1", "flair"), ("train", "val", "test"), 355, 1000, 512   # S477_*: only the trial sets them
NEAR, NOTHING = 1e-6, .05
TASK = "task's error, training people, moved scans: first and last 50 steps", "task's error, other people, scans as they are"   # run477.check's names
HEAD, TAIL = "adni_n4_96_codebatch_predict0_", "c512_20k_j1p5_aeenc_scanonly_s"
WITHOUT = {"NA": f"stage418p/exports/{HEAD}aimlocal418_small256w0_{TAIL}", "NB": f"stage415/exports/{HEAD}small256w4_{TAIL}", "ND": f"stage418p/exports/{HEAD}aimlocal418_small256w0_stillown_{TAIL}"}
USUAL, CLEAN = ["U1", "U2", "U3"], ["NA42", "NA1", "NA2", "NB42", "NB1", "NB2", "ND42"]
WHAT = {"A": "LD, the paper's fine-detail task", "B": "RC, the paper's small matches", "C": "fine detail with coarser patterns, before the move", "D": "LD's patterns, before the move"}


def files_of(adni, tag):
    if tag[0] == "U":
        return {LAST: adni / f"stage364/exports/con_32_s{tag[1:]}_step{LAST:05d}.npz"}
    if tag[0] == "N":
        return {20000: adni / f"{WITHOUT[tag[:2]]}{tag[2:]}_step20000.npz"}
    return {k: adni / f"stage477/exports/{tag}_step{k:05d}.npz" for k in range(EVERY, LAST + 1, EVERY)}


class Reader:
    """score364.read's: the same people, folds, reader and resamples."""

    def __init__(self, adni):
        import code_to_code as T
        import score305
        import score345
        import spots355

        score345.UNITS = UNITS
        self.n, self.volume, self.own, _ = spots355.people_of(adni)
        self.ids = {s: np.load(adni / f"bank_n4_96/{s}_ids.npy", allow_pickle=True).astype(str) for s in SPLITS}
        self.beside, self.alone, self.folds, self.m = score305.predict_blocks(UNITS + 1), score305.predict_blocks(UNITS), T.fold_list(len(self.own)), len(self.own) - self.n
        self.rows = np.vstack([np.arange(self.m), np.random.default_rng(SEED).integers(self.m, size=(DRAWS, self.m))])
        r = np.random.default_rng([477, 4])   # check 4: the amounts exchanged between people, training and new people apart
        self.mixed = self.own[np.concatenate([r.permutation(self.n), self.n + r.permutation(self.m)])]

    def codes(self, file, step):
        import score345

        return score345.codes(file, step, self.ids)

    def r2(self, code, target, beside=True):
        import core281
        import spot340 as S

        x = np.column_stack([code, self.volume]) if beside else code
        p = core281.cross_predict(x, target[:, None], self.folds, self.beside if beside else self.alone)[1]
        return S.r2(target[self.n:], p["kernel"][self.n:, 0], self.rows)


def read(tag, O, adni):
    import score260

    score260.CURRENT["label"] = tag
    q, at, r, brain, mixed = Reader(adni), [], [], [], None
    for step, file in files_of(adni, tag).items():
        both = q.codes(file, step)
        r += [q.r2(both[v], q.own) for v in range(2)]
        if tag[0] in "ABCDU":
            brain += [q.r2(both[v], q.volume, False) for v in range(2)]
        at.append(step)
        if step == max(files_of(adni, tag)):
            mixed = np.array([q.r2(both[v], q.mixed)[0] for v in range(2)])
        print(f"{tag} step {step}: read", flush=True)
    path = O / f"parts/{tag}.npz"
    np.savez(path.with_name(f".{tag}.npz"), steps=at, r=np.array(r).reshape(len(at), 2, -1), volume=np.array(brain).reshape(-1, 2, 1 + DRAWS), mixed=mixed, people=[q.n, q.m])
    path.with_name(f".{tag}.npz").rename(path)


def known(O, adni):
    far = 0.0
    for t in USUAL:
        with np.load(adni / f"stage364/parts/con_32_s{t[1:]}.npz") as a, np.load(O / f"parts/{t}.npz") as b:
            far = max(far, float(np.abs(a["r"][-1] - b["r"][-1]).max()))
    return far


def look(O, adni):
    """Reads C1's last step only. The usual network of seed 1 must read as stage 364 saved it, and exchanged amounts must not be read."""
    q = Reader(adni)
    with np.load(adni / "stage364/parts/con_32_s1.npz") as d:
        both = q.codes(files_of(adni, "U1")[LAST], LAST)
        far = max(float(np.abs(q.r2(both[v], q.own) - d["r"][-1, v]).max()) for v in range(2))
    both = q.codes(files_of(adni, "C1")[LAST], LAST)
    got, mixed = [float(q.r2(both[v], q.own)[0]) for v in range(2)], [float(q.r2(both[v], q.mixed)[0]) for v in range(2)]
    if not far <= NEAR or not max(mixed) <= NOTHING:
        said = f"CHECK FAILS: the usual network of seed 1 comes back within {far:.1e}; exchanged amounts read {max(mixed):.3f}"
    else:
        said = f"C, seed 1, step {LAST}: T1 {got[0]:.3f}, FLAIR {got[1]:.3f} (the usual network of seed 1 comes back within {far:.1e}; exchanged amounts read at most {max(mixed):.3f})\n" + ("GO ON" if W.go_on(*got) else "STOP")
    (O / "look.txt").write_text(said + "\n")
    print(said, flush=True)


def rule(out, O, adni):
    have = {k: [f"{k}{s}" for s in (1, 2, 3) if (adni / f"stage477/DONE_{k}{s}").exists()] for k in "ABCD"}
    bad = [f"arm {k} has {len(have[k])} of 3 copies" for k in "AB" if len(have[k]) != 3]
    tags = [t for v in have.values() for t in v]
    got = {}
    for t in tags + USUAL + CLEAN:
        with np.load(O / f"parts/{t}.npz") as z:
            got[t] = {k: z[k] for k in z.files}
        if got[t]["r"].shape[2] != 1 + DRAWS or not np.isfinite(got[t]["r"]).all() or got[t]["steps"].tolist() != list(files_of(adni, t)):
            bad.append(f"{t} is not whole")
    if got["U1"]["people"].tolist()[1] != W.PEOPLE and "S477_STEPS" not in os.environ:
        bad.append(f"{got['U1']['people'].tolist()} people")
    far, asked, curves = known(O, adni), json.loads((O / "asked.json").read_text()), {t: json.loads((O / f"curves/{t}.json").read_text()) for t in tags}
    bad += [f"the usual networks come back only within {far:.1e}"] * (not far <= NEAR)
    bad += [f"{t}, trained without spots, reads {float(got[t]['r'][-1, v, 0]):.3f} from {VIEWS[v]}" for t in CLEAN for v in range(2) if not got[t]["r"][-1, v, 0] <= NOTHING]
    bad += [f"exchanged amounts are read from {t}: {got[t]['mixed'].max():.3f}" for t in got if not got[t]["mixed"].max() <= NOTHING]
    res = {"checks failed": bad, "the usual networks come back within": far, "without spots, highest": max(float(got[t]["r"][-1, :, 0].max()) for t in CLEAN), "exchanged amounts, highest": max(float(x["mixed"].max()) for x in got.values()), "copies": have}
    if not bad:
        last = lambda ts, v: np.stack([got[t]["r"][-1, v] for t in ts])
        res["arms"] = {}
        for k in "ABC":
            if len(have[k]) == 3:
                cells = [W.cell(last(have[k], v), last(USUAL, v)) for v in range(2)]
                res["arms"][k] = {"word": W.arm(*(c["word"] for c in cells)), "T1": cells[0], "FLAIR": cells[1]}
        late = lambda r: float(r[-1, 0] - (r[-4, 0] + r[-3, 0]) / 2) if len(r) >= 4 else None   # step 20,000 minus the middle of 14,000 and 16,000: the last 5,000 steps
        res["runs"] = {t: {"steps": got[t]["steps"].tolist(), **{v: got[t]["r"][:, i, 0].tolist() for i, v in enumerate(VIEWS)}, "interval": [[float(x) for x in np.percentile(got[t]["r"][-1, i, 1:], [2.5, 97.5])] for i in range(2)],
                           "rise over the last 5,000 steps": [late(got[t]["r"][:, i]) for i in range(2)], "brain volume": got[t]["volume"][-1, :, 0].tolist()} for t in tags}
        res["usual"] = {t: {"last": got[t]["r"][-1, :, 0].tolist(), "brain volume": got[t]["volume"][-1, :, 0].tolist()} for t in USUAL}
        res["asked for, no network"] = {k: asked["reads"][k] for k in asked["reads"] if "no spots" not in k}
        res["training"] = curves
    Path(out).write_text(json.dumps(res, indent=1))
    show(res)


def show(r):
    if r["checks failed"]:
        return print("\n".join(f"CHECK FAILS: {b}" for b in r["checks failed"]) + "\nNOTHING IS READ")
    e = lambda c: f"{c['word']}; reads {c['reads']:.3f}, gain {c['gain']:+.3f} [{c['low']:+.3f}, {c['high']:+.3f}] ({' '.join(f'{x:+.3f}' for x in c['copies'])})"
    print(f"CHECKS PASS: the usual networks come back within {r['the usual networks come back within']:.1e}; networks trained without spots read at most {r['without spots, highest']:.3f}; exchanged amounts at most {r['exchanged amounts, highest']:.3f}\n")
    for k, x in r["arms"].items():
        print(f"{k} ({WHAT[k]}): {x['word']}\n  T1: {e(x['T1'])}\n  FLAIR: {e(x['FLAIR'])}")
    print("\nrun | T1 | FLAIR | rise over the last 5,000 steps T1, FLAIR | brain volume T1, FLAIR")
    for t, x in r["usual"].items():
        print(f"usual, seed {t[1]} | {x['last'][0]:+.3f} | {x['last'][1]:+.3f} | | {x['brain volume'][0]:.3f}, {x['brain volume'][1]:.3f}")
    for t, x in r["runs"].items():
        rise = ", ".join("-" if v is None else f"{v:+.3f}" for v in x["rise over the last 5,000 steps"])
        print(f"{t[0]} seed {t[1]} | " + " | ".join(f"{x[v][-1]:+.3f} [{lo:+.3f}, {hi:+.3f}]" for v, (lo, hi) in zip(VIEWS, x["interval"])) + f" | {rise} | {x['brain volume'][0]:.3f}, {x['brain volume'][1]:.3f}")
    print("\nevery saved step, T1/FLAIR")
    for t, x in r["runs"].items():
        print(f"{t}: " + "  ".join(f"{s // 1000}k {a:.2f}/{b:.2f}" for s, a, b in zip(x["steps"], x["t1"], x["flair"])))
    print("\nasked for by the tasks, no network: " + "; ".join(f"{k} {a:.2f}/{b:.2f}" for k, (a, b) in r["asked for, no network"].items()))
    for t, c in r["training"].items():
        end = c["curve"][-1]
        task = f"in a small match right, others and training people {end['small']['validation']['right']:.3f}, {end['small']['training']['right']:.3f}" if t[0] == "B" else f"task's error T1, FLAIR: training {c[TASK[0]][-1]}, others {[round(x, 3) for x in list(c[TASK[1]].values())[-1]]}"
        print(f"{t}: matched among all, others {end['matched']:.3f} (usual {c['partner'][-1]['matched']:.3f}), training people {end['matched, training people']:.3f} (usual {c['partner'][-1]['matched, training people']:.3f}); {task}")


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("read", "look", "rule"))
    q.add_argument("rest", nargs="+")
    q.add_argument("--adni", type=Path, required=True)
    a = q.parse_args()
    if a.what == "read":
        read(a.rest[0], Path(a.rest[1]), a.adni)
    elif a.what == "look":
        look(Path(a.rest[0]), a.adni)
    else:
        rule(a.rest[0], Path(a.rest[1]), a.adni)
