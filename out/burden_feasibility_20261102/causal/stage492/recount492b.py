"""Stage 492, part B counted again (RULES.md, gate 4). Written before any number of the stage existed, without the code of other492.py or of the programs it calls. The answers, the joins and the copies' interval are those of part A's second
program (recount492.py); study means, straight line, curved step and the volumes are stage 463's second program's (recount463.py, as it is); R2 in every draw and the words are written again from the rules.
Shared: people.npz, each person's fold, the draws and the penalties' grid (stage 425).
  python recount492b.py O A [JOBS]"""
import json
import sys

import numpy as np

import recount463 as C   # reads O and A from the command line
import recount492 as R

O, A, p = C.O, C.A, C.p
WHERE = {"N": (O / "codes", "k"), "P": (A / "stage425/codes", "r"), "U": (A / "stage460/codes", "p")}
SETS = [f"{k}{s}" for k in ("NP", "NN", "N", "P", "U") for s in R.AFTER]


def fresh(k, s):
    """The new people's 512 numbers, in the order of people.npz."""
    folder, letter = WHERE[k]
    with np.load(folder / f"{letter}{s}.npz") as d:
        place = {r: i for i, r in enumerate(d["rows"])}
        return d["code"][:, [place[r] for r in p.rows]]


def code_of(name):
    people = np.load(A / "stage384/ids.npy").astype(str).tolist()
    if name == "E0":   # described: the first program's numbers, read again only
        with np.load(O / "local/set_E0.npz") as d:
            return np.stack([d["t1"], d["flair"]])
    if name[0] == "U":
        return fresh("U", int(name[1:]))
    if name[0] == "N" and name[1].isdigit():
        s = int(name[1:])
        return R.turned(R.answers(A, s, people, fresh("N", s))[0])[:, len(people):]
    return R.side_by_side(A, name, people, fresh)[:, len(people):]


def across(x, y, fit, out):
    """One scan type's numbers for the people of out from the other's; study means are out of both."""
    lam, u = np.linalg.eigh(x[fit] @ x[fit].T)
    lam, here = np.where(lam > lam[-1] * 1e-10, lam, 0), C.study[fit]
    share, penalties = np.array([1 / (here == s).sum() for s in here]), lam[-1] * 10.0 ** np.linspace(-7, 1, 25)
    q = penalties[np.array([C.errors(lam, u, y[fit], a, share) for a in penalties]).argmin(0)]
    return x[out] @ x[fit].T @ (u @ ((u.T @ y[fit]) / (lam[:, None] + q)))


def reading(name):
    """In every draw of people: R2 of the volumes, both kinds alike, and the agreement of the two scan types."""
    C.lowest[0] = np.inf
    x, seen, pred, miss = code_of(name), np.zeros(p.y.shape), np.zeros(p.y.shape), np.zeros((2, 2, len(p.study)))
    for fit, out in p.folds:
        both = [C.centred(v, fit) for v in x]
        both = [C.centred(z / z[fit].std(0), fit) for z in both]
        gram = sum(z @ z.T for z in both)
        for v in (0, 1):
            miss[:, v, out] = ((both[v][out] - across(both[1 - v], both[v], fit, out)) ** 2).sum(1), (both[v][out] ** 2).sum(1)
        t = C.volumes(fit)
        t = t / t[fit].std(0)
        seen[out], pred[out] = t[out], C.guess(gram, 2 * x.shape[2], fit, out, t[fit], C.GRID, ("left out",))["left out"]
    got = []
    for w in p.weight:
        total = 0
        for g in C.groups:
            y, v = seen[g], w[g][:, None]
            total = total + (v * (y - (v * y).sum(0) / max(v.sum(), 1)) ** 2).sum(0)
        r2 = 1 - (w[:, None] * (seen - pred) ** 2).sum(0) / total
        got.append(np.mean([r2[p.kind == k].mean() for k in np.unique(p.kind)]))
    agree = [np.mean([1 - w @ miss[0, v] / (w @ miss[1, v]) for v in (0, 1)]) for w in p.weight]
    if not np.isfinite([got, agree]).all():
        raise SystemExit(f"{name} is not finite")
    return {"read": np.array(got), "agree": np.array(agree), "lowest": C.lowest[0]}


def main():
    from joblib import Parallel, delayed

    import recount492b as me

    jobs, said = int(sys.argv[3]) if sys.argv[3:] else 4, json.loads((O / "answer.json").read_text())
    sets, beside = SETS + ["E0"] * ("E0" in said["values"]), "described: N minus the numbers it is asked for"
    got = dict(zip(sets, Parallel(n_jobs=jobs, batch_size=1)(delayed(me.reading)(n) for n in sets)))
    got |= {f"E{s}": got["E0"] for s in R.AFTER if "E0" in got}   # one set beside each copy of the network
    far = max(abs(float(got[n][k][0]) - said["values"][n][k]) for n in sets for k in ("read", "agree"))
    apart, words = 0.0, {}
    for q, (i, j) in ({"5": ("N", "U"), "6": ("NP", "NN")} | ({beside: ("N", "E")} if "E0" in got else {})).items():
        v, lo, hi, each = d = R.three([got[f"{i}{s}"]["read"] - got[f"{j}{s}"]["read"] for s in R.AFTER])
        closer = R.three([got[f"{i}{s}"]["agree"] - got[f"{j}{s}"]["agree"] for s in R.AFTER])
        if q != beside:
            words[q] = R.holds(d) if q == "5" else R.says(d)
        for mine, key in (((v, lo, hi, *each), "both kinds"), ((*closer[:3], *closer[3]), "agreement")):
            first = said["gaps"][q][key]
            apart = max(apart, *(abs(a - b) for a, b in zip(mine, (*first[:3], *first[3]))))
        print(f"{q}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}] {words.get(q, 'no word')}; the first program {said['words'].get(q, 'no word')}; agreement {closer[0]:+.4f} [{closer[1]:+.4f}, {closer[2]:+.4f}]")
    print(f"largest distance, one value {far:.1e}, differences and intervals {apart:.1e}; smallest denominator {min(x['lowest'] for x in got.values()):.1e}")
    print("RECOUNT AGREES" if far <= .002 and apart <= .002 and words == said["words"] else "RECOUNT DIFFERS")


if __name__ == "__main__":
    main()
