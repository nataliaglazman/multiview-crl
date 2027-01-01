"""Stage 504 counted again (RULES.md, gate 6). Written before any number of the stage existed, without score504.py's code or that of the programs it calls (score499, score492, other492, align474).
Codes and joins are made again from the networks' own files. The step, the readers, the levels and the copies' interval are those of the second programs of stages 492 and 499 (recount492.py, recount492b.py, recount499.py, as they are), which are handed
this stage's networks below. New here: which networks, the joins, the fixed strength, question 4's word and what follows.
Shared: who the people are, their folds and draws, the five parts of the 431, the penalties' grid, the weights of the measures. Not counted again: what has no word (C and W alone, B, groups of measures, single studies) and the exchanged people.
  python recount504.py B A O [JOBS]     B: O/b, where the list of the new people is; A: adni; O: this stage's folder"""
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

import recount499 as Z   # reads B and A from the command line

R, Q, W, A, SEEDS, T = Z.R, Z.Q, Z.W, Z.A, Z.SEEDS, Z.T
ONE_MM, TWO_MM = "adni_n4_192_codebatch_predict0_{}c512_20k_j3_aeenc5_scanonly_s{}", "adni_n4_96_codebatch_predict0_aimalign481_c512_20k_j1p5_aeenc_scanonly_s{}"
PEOPLE = np.load(A / "stage384/ids.npy").astype(str).tolist()
QUESTIONS = {"1": ("MP", "MM"), "2a": ("MP", "MC"), "2b": ("MP", "MW")}
JOINS = [f"{k}{s}" for k in ("MP", "MM", "MC", "MW") for s in SEEDS]
FAR = [f"{k}{s}_{t}" for k in ("MP", "MM", "MC", "MW", "M", "N") for s in SEEDS for t in T]


def files(k, s):
    """Where a network's codes are: ADNI's people, the new people."""
    return {"M": (f"stage493/net/exports/{ONE_MM.format('aimalign493_', s)}_step20000.npz", f"stage504/b/codes/f{s}.npz"), "N": (f"stage{481 if s == 42 else 487}/exports/{TWO_MM.format(s)}_step20000.npz", f"stage492b/codes/k{s}.npz"),
            "C": (f"stage276/exports/{ONE_MM.format('', s)}_step20k.npz", f"stage425/codes/c{s}.npz"), "W": (f"stage421/exports/{ONE_MM.format('small256w4_', s)}_step20000.npz", f"stage425/codes/n{s}.npz"),
            "P": (f"stage330/joined/F16_s{s}.npz", f"stage425/codes/r{s}.npz")}[k]


def network(k, s, new):
    """One network's numbers (2, people, numbers), ADNI's people first, then the new ones if asked for; and how many it was trained on. M and N: their answers, by torch's own layer, turned as they are scored."""
    old, fresh, more = *files(k, s), None
    if new:
        with np.load(A / fresh) as d:
            place = {r: i for i, r in enumerate(d["rows"])}
            more = d["code"][:, [place[r] for r in Z.p.rows]]
    x, n = R.whole(A / old, PEOPLE, more)
    if k in "CWP":
        return x, n
    import torch

    small = torch.load(A / f"runs/{ONE_MM.format('aimalign493_', s) if k == 'M' else TWO_MM.format(s)}/model_20000.pt", map_location="cpu", weights_only=True)["small"]
    layer, x = torch.nn.Linear(*small["say.1.weight"].shape[::-1]).double(), torch.as_tensor(x)
    layer.load_state_dict({"weight": small["say.1.weight"], "bias": small["say.1.bias"]})
    with torch.no_grad():
        return R.turned(layer((x - x[:, :n].mean(1, keepdim=True)) / (x[:, :n].std(1, keepdim=True) + 1e-6)).numpy()), n


def numbers(name, new=True):
    """A code alone, or two side by side: each centred on the training people, its numbers at one spread (not the answers), a total variance of 1, then the fixed turn."""
    pair, s, made = name.rstrip("0123456789"), int(name.lstrip("MNPCW")), []
    for i, k in enumerate(pair):
        x, n = network(k, R.AFTER[s] if i and k == pair[0] else s, new)
        if len(pair) == 1:
            return x, n
        x = x - x[:, :n].mean(1, keepdims=True)
        if k in "CWP":
            x = x / x[:, :n].std(1, keepdims=True)
        made.append(x / np.sqrt((x[:, :n] ** 2).mean(1).sum(1))[:, None, None])
    return R.turned(np.concatenate(made, axis=2)), n


def only_old(A, name, people):
    return numbers(name, False)[0]


def only_new(name):
    return numbers(name)[0][:, len(PEOPLE):]


def everybody(name):
    return *numbers(name), len(PEOPLE)


R.side_by_side, Q.code_of, Z.everybody = only_old, only_new, everybody   # the earlier second programs ask these for a code


def usual(name):
    """The usual reader and the agreement on ADNI's 272 people after every number of trips (recount492.one saves them)."""
    R.one(Path(sys.argv[3]) / "a", A, name, T, *W.shared(A / "stage492"), PEOPLE)


def other(name, t):
    return Z.in_adni(name, t)


def away(piece, trips):
    return Z.reading(piece, trips)


def within(name, trips):
    """Agreement in ADNI's 431 people: the step's penalties and the line from four parts, judged on the fifth."""
    x, first, n = everybody(name)
    x, part, miss = x[:, :n], np.random.default_rng(499).permutation(n - first) % 5, np.zeros((len(trips), 2, 2))
    for f in range(5):
        a, b = first + np.flatnonzero(part != f), first + np.flatnonzero(part == f)
        for i, z in enumerate(Z.walked(x, first, a, trips)):
            miss[i] += Z.missed(z, a, b).sum(2)
    return (1 - miss[:, 0] / miss[:, 1]).mean(1)


def kept(folder, what, *q):
    """One piece of work, kept when it is finished: a new start goes on from there (the job has checked programs and inputs again)."""
    path = Path(folder) / f"{'_'.join([what, *(str(len(x) if isinstance(x, tuple) else x) for x in q)])}.pkl"
    if not path.exists():
        half = path.with_suffix(".part")
        half.write_bytes(pickle.dumps(globals()[what](*q)))
        os.replace(half, path)
    return pickle.loads(path.read_bytes())


def reads(d):
    """Question 4, stage 493's words."""
    if d is None:
        return "OUT OF REACH"
    v, lo, hi, each = d
    if v >= .015 and lo > 0 and all(c > 0 for c in each):
        return "READS MORE"
    return "NOT MORE" if v < .015 and hi < .03 else "CAN'T TELL"


def last(w):
    """The tables under "What follows"."""
    first, why = "CAN'T TELL", "-"
    if w["1"] == "ADDS":
        first = "THE REGIONS STILL ADD BESIDE THE 1 MM NETWORK" + ("" if w["1, ADNI"] == "ADDS" else ", IN FOUR OTHER STUDIES")
        table = {("ADDS", "ADDS"): "IT IS THE REGIONS", ("ADDS", "NOTHING TO ADD"): "SMALL MATCHES ADD AS MUCH AS REGIONS"}
        why = "ANY OTHER 1 MM NETWORK ADDS AS MUCH" if w["2a"] == "NOTHING TO ADD" else table.get((w["2a"], w["2b"]), "REGIONS OR ANOTHER NETWORK: CAN'T TELL")
    elif w["1"] == "NOTHING TO ADD" and w["1, ADNI"] != "ADDS":
        first = "NO GAIN FROM THE REGIONS BESIDE THE 1 MM NETWORK"
    system = "THE FINISHED SYSTEM IS BETTER AT 1 MM" if w["3"] == "ADDS" and w["3, agreement"] == "KEEPS THE AGREEMENT" else "THE 2 MM NETWORK STAYS IN THE FINISHED SYSTEM"
    return {"what follows": first, "where it comes from": why, "the finished system": system}


def main():
    from joblib import Parallel, delayed

    import recount504 as me

    O, jobs = Path(sys.argv[3]), int(sys.argv[4]) if sys.argv[4:] else 4
    said, chosen, before = json.loads((O / "answer.json").read_text()), json.loads((O / "strength.json").read_text()), {f: json.loads((A / f"stage499/{f}.json").read_text()) for f in ("strength", "answer")}
    run = lambda todo: dict(zip(todo, Parallel(n_jobs=jobs, batch_size=1)(delayed(me.kept)(O / "a/local/recount", *q) for q in todo)))
    (O / "a/local/recount").mkdir(exist_ok=True)
    done = run([("usual", n) for n in JOINS] + [("within", f"MP{s}", T) for s in SEEDS] + [("within", f"MM{s}", (0,)) for s in SEEDS] + [("other", n, t) for t in T for n in JOINS]
               + [("away", n, 0) for n in FAR] + [("away", f"NP{s}_fixed", before["strength"]["trips"]) for s in SEEDS])   # the long ones first, none waits for another
    here, parted = {}, 0.0
    for n in JOINS:
        here[n] = []
        for t in T:
            with np.load(O / f"a/local/recount/{n}_{t}.npz") as d:
                here[n].append({"agree": d["agree"], "read": d["read"], "swap": done["other", n, t]["swap"]})
                parted = max(parted, float(np.abs(d["agree"] - done["other", n, t]["agree"]).max()) / (.002 if 0 < t < 1 else 1e-8))   # both readers met the same codes: the same numbers, but for rounding, which a power below 1 makes visible
    path, goal = sum(done["within", f"MP{s}", T] for s in SEEDS) / 3, sum(done["within", f"MM{s}", (0,)][0] for s in SEEDS) / 3
    trips = float(W.reach([goal], [{"agree": [q], "read": [t]} for q, t in zip(path, T)])[0])
    trips = T[-1] if np.isnan(trips) else round(trips, 2)
    done |= run([("away", f"MP{s}_fixed", trips) for s in SEEDS])
    got = {q[1]: x for q, x in done.items() if q[0] == "away"}

    theirs, gone = {"agree": "agree", "read": "read|both kinds", "swap": "other|both kinds"}, {}
    for n, x in got.items():
        first = (before["answer"] if n[:2] == "NP" else said)["values"][n]
        gone[n] = max(abs(float(x[k][0]) - first[q]) for k, q in theirs.items())
    for n, points in here.items():
        for t, x in zip(T, points):
            gone[f"ADNI|{n}|{t}"] = max(abs(float(x[k][0]) - said["values"][f"ADNI|{n}|{t}"][q]) for k, q in theirs.items())
    far_path = lambda k, s: [got[f"{k}{s}_{t}"] for t in T]
    d, first, words = {}, {}, {}
    for q, (i, j) in QUESTIONS.items():
        for tail, points in (("", far_path), (", ADNI", lambda k, s: here[f"{k}{s}"])):
            for what in ("read", "swap"):
                gaps = [R.same_agreement(points(i, s), points(j, s), what) for s in SEEDS]
                d[q + tail, what], first[q + tail, what] = None if any(g is None for g in gaps) else R.three(gaps), (said["same agreement"][q + tail] or {}).get(theirs[what])
            words[q + tail] = Z.word(d[q + tail, "read"], d[q + tail, "swap"])
    for what in theirs:
        d["3", what], first["3", what] = R.three([got[f"MP{s}_fixed"][what] - got[f"NP{s}_fixed"][what] for s in SEEDS]), said["finished"][theirs[what]]
    gaps = [R.same_agreement(far_path("M", s), far_path("N", s)) for s in SEEDS]
    d["4", "read"], first["4", "read"] = None if any(g is None for g in gaps) else R.three(gaps), (said["same agreement"]["4"] or {}).get(theirs["read"])
    words |= {"3": Z.word(d["3", "read"], d["3", "swap"]), "3, agreement": Z.keeps(d["3", "agree"]), "4": reads(d["4", "read"])}
    words |= last(words)
    apart = 0.0
    for k, mine in d.items():
        if (mine is None) != (first[k] is None):
            apart = np.inf
        elif mine:
            apart = max(apart, *(abs(i - j) for i, j in zip((*mine[:3], *mine[3]), (*first[k][:3], *first[k][3]))))
        print(f"{k[0]}, {k[1]}: " + ("out of reach" if mine is None else f"{mine[0]:+.4f} [{mine[1]:+.4f}, {mine[2]:+.4f}]"))
    print("; ".join(f"{k}: {v}, the first program {said['words'][k]}" for k, v in words.items()))
    print(f"trips chosen on ADNI {trips}, the first program {chosen['trips']}; largest distance, one value {max(gone.values()):.1e} ({max(gone, key=gone.get)}), differences and intervals {apart:.1e}, the two readers' agreement {parted:.1e} of what is allowed; smallest denominator {min(x['lowest'] for x in got.values()):.1e}")
    print("RECOUNT AGREES" if max(gone.values()) <= .002 and apart <= .002 and parted <= 1 and abs(trips - chosen["trips"]) < .015 and words == said["words"] else "RECOUNT DIFFERS")


if __name__ == "__main__":
    main()
