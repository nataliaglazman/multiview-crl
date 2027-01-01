"""Stage 501 (RULES.md): between two scans of one person, is the new network steadier than the formula it is asked with?
  python steady501.py gate [JOBS]   before the rules are frozen: the networks on the repeat scans, the formula on ADNI's own scans only -> gates.json, gates.txt
  python steady501.py run [JOBS]    everything, and only when the rules are frozen -> steady.json, steady.txt
Lab PC, processors only. Scans, groups of scans, measures and intervals are the functions of stages 484 and 486, as they are. Codes stay in memory; only group results are written."""
import functools
import json
import os
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

import rescan486 as R

HERE, A = Path(__file__).resolve().parent, R.A
TRIAL, W = "S501" in os.environ, Path(os.environ.get("S501", "/data/natalia"))   # S501: the folder of a rehearsal, with made-up files under the same names
FILES = {"42": "stage486/aligned_42.pt", "1": "stage491/aligned_1.pt", "2": "stage491/aligned_2.pt", "formula": "stage501/asked_B.npz"}
SHA = {"usual": A.CHECKSUMS[0], "42": R.NEW, "1": "bd248498f19b51482964bcbdb6a50e840768f5df47647c5d50b31ecd2a71c1d1", "2": "08949a03f8a49c68a86c724a0c1e70f5aff5c1f0053a29e28205df69918b98e7",
       "formula": "61a9b4c11a34f13f581a7bf64e1e5ca8c31b05b9b6cff946011769e7f9da1048"}
SEEDS, STAGES = ("42", "1", "2"), Path("/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal")
SCALINGS, OTHERS, MAIN = ("standard", "raw", "cohort"), ("raw", "cohort"), ("scanner", "motion")
LINES = {"scanner": .010, "motion": .014, "repeat": .004, "less_motion": .008}   # RULES.md: a tenth of the network's own (stage 486: .0957, .1350, .0396, .0844)
NAMES = {"usual": "usual network", "code": "new network, its code", "answers": "new network, its answers", "formula": "the formula"}
GROUPS = {"1 to 10": (0, 10), "11 to 50": (10, 50), "51 to 150": (50, 150), "151 to 292": (150, 292)}
KNOWN = {"formula": (.6449932903672291, .307797445630942), "answers 42": (.6409441836349312, .3070354416161414), "answers 1": (.6391561982442311, .30551866478876477), "answers 2": (.6425910767575571, .3044463371243781)}
# KNOWN: agreement and reading in the 272, back/answer.json of stages 486 and 487
MISSED, BLANK, STEP = (.1267, .1101), "(blank: to be filled in before freezing)", 16   # MISSED: T1, FLAIR, stage 486's gate 1, other people


# --- nothing of the formula on a repeat scan before the rules are frozen ---------------------------------------------------


def frozen():
    """Refuses unless RULES.md and the programs are the frozen ones and the expectation is written down."""
    f = HERE / "frozen.sha256"
    if not f.exists() or not (HERE / "frozen_at.txt").exists():
        raise SystemExit("REFUSED: the rules are not frozen, and before that the formula is not used on a repeat scan")
    sums = {q[1].lstrip("*"): q[0] for q in (line.split(maxsplit=1) for line in f.read_text().splitlines())}
    if not {"RULES.md", "steady501.py", "recount501.py"} <= set(sums):
        raise SystemExit("REFUSED: the frozen list leaves out the rules or a program")
    for name, want in sums.items():
        if sha256((HERE / name).read_bytes()).hexdigest() != want:
            raise SystemExit(f"REFUSED: {name} is not the frozen one")
    if BLANK in (HERE / "RULES.md").read_text():
        raise SystemExit("REFUSED: what is expected is not written down")


# --- codes, in memory -----------------------------------------------------------------------------------------------------


def sums():
    return json.loads((W / "sums.json").read_text()) if TRIAL else SHA


def networks(seed):
    """Stage 484's own pass over all scans with the usual network and this copy, on processors, and stage 486's answers. {name: (clean, changed, repeats)}, the training people's answers, the public scans, the changes of contrast."""
    import torch

    torch.nn.Module.cuda = torch.Tensor.cuda = lambda x, *_: x   # stage 486's function for the training people's codes asks for the card
    A.CHECKSUMS = sums()["usual"], sums()[seed]
    c, h, r, public, power = A.encode(W / FILES[seed], "cpu")
    train, layer = R.training_codes(W / FILES[seed])
    say = lambda both: [R.answers(x, train[v], layer) for v, x in enumerate(both)]
    got = {"code": (c[1], h[1], [x[1] for x in r]), "answers": (np.stack(say(c[1])), np.stack(say(h[1])), say([x[1] for x in r]))}
    if seed == SEEDS[0]:
        got["usual"] = c[0], h[0], [x[0] for x in r]
    return got, say(train), public, power


@functools.lru_cache(1)
def nets():
    import pairs476

    return pairs476.load(W / FILES["formula"])[0]


def changes(n):
    return np.random.default_rng(484).uniform(-.3, .3, (2, n))   # stage 484's draw; run() compares


def formula(view, what, start):
    """The formula's numbers of up to 16 scans of one type (stage 476's program), and the share of each scan's raw numbers that it cuts.
    what: "held", "train": ADNI's people; only with frozen rules "changed" (held, with another contrast) and "repeats" (the public scans)."""
    import pairs476
    import torch

    if what not in ("held", "train"):
        frozen()
    v, cut = A.VIEWS.index(view), []
    net, (people, ix, public) = nets()[v], A.scans.scans()
    held, some = people["held"].astype(bool), slice(start, start + STEP)
    if what == "repeats":
        x = np.stack([np.load(r["file"])["x"].astype(np.float32) for r in [r for r in public if r["view"] == view][some]])
    else:
        x = np.load(A.scans.L / f"scan_{view}.npy", mmap_mode="r")[ix[~held if what == "train" else held][some]].astype(np.float32)
    x = torch.as_tensor(x)[:, None]
    if what == "changed":
        x = A.style420.curve(x, np.exp(changes(int(held.sum()))[v, some]))

    def numbers(y):
        raw = type(net).numbers(net, y)
        cut.append((((raw - net.average) / net.spread).abs() > pairs476.CUT).float().mean(1))
        return raw

    net.numbers = numbers
    return net(x).numpy().astype(float), torch.cat(cut).numpy()


def turned(both):
    import layers409

    return layers409.turned(both)   # the study's fixed turn, sizes kept: stage 492's way


def everything(what, jobs):
    """All codes. what: the kinds of scans that the formula is used on."""
    from joblib import Parallel, delayed

    import steady501 as me   # so that the helpers find these functions by name

    for name, f in FILES.items():
        A.require(sha256((W / f).read_bytes()).hexdigest() == sums()[name], f"{f} is not the file named in the rules")
    people, _, public = A.scans.scans()
    many = lambda view, w: {"train": int((~people["held"].astype(bool)).sum()), "repeats": sum(r["view"] == view for r in public)}.get(w, int(people["held"].sum()))
    asked = [(view, w, i) for w in what for view in A.VIEWS for i in range(0, many(view, w), STEP)]
    done = Parallel(n_jobs=jobs)([delayed(me.networks)(s) for s in SEEDS] + [delayed(me.formula)(*q) for q in asked])
    nets_, parts = dict(zip(SEEDS, done)), dict(zip(asked, done[len(SEEDS):]))
    A.require(np.array_equal(nets_["42"][3], changes(nets_["42"][3].shape[1])), "not stage 484's changes of contrast")
    told, cut = ({w: [np.concatenate([parts[q][j] for q in asked if q[:2] == (view, w)]) for view in A.VIEWS] for w in what} for j in (0, 1))
    A.require(all(np.isfinite(x).all() for t in told.values() for x in t), "the formula gives numbers that are not finite")
    return nets_, {w: turned(t) for w, t in told.items()}, cut


# --- measures and words ------------------------------------------------------------------------------------------------------


def mean_of(copies):
    """Stage 486's measures of several copies: their mean, volunteer by volunteer."""
    return {k: mean_of([c[k] for c in copies]) for k in copies[0]} if isinstance(copies[0], dict) else np.mean(copies, 0)


def word(pair, own, copies, line):
    """pair: network minus formula, stage 486's beside(): [value, low, high] in each scaling. own: how far the network itself moves, in each scaling. copies: the difference of each copy by itself."""
    value, low, high = pair["standard"]
    others = [pair[k][0] for k in OTHERS]
    if max(-low, high) <= line and max(map(abs, copies)) <= line and all(abs(x) <= .1 * own[k] for k, x in zip(OTHERS, others)):
        return "AS STEADY"
    for sign, name in ((-1, "LOWER"), (1, "HIGHER")):
        if sign * value >= line and min(sign * low, sign * high) > 0 and min(sign * x for x in (*others, *copies)) > 0:
            return name
    return "UNRESOLVED"


def overall(scanner, motion):
    two = {scanner, motion}
    if len(two) == 1:
        return {"LOWER": "THE NETWORK IS STEADIER", "AS STEADY": "THE FORMULA IS AS STEADY", "HIGHER": "THE FORMULA IS STEADIER"}.get(scanner, "CAN'T TELL")
    if two == {"LOWER", "HIGHER"}:
        return "MIXED"
    return "THE NETWORK IS STEADIER IN PART" if "LOWER" in two else "THE FORMULA IS STEADIER IN PART" if "HIGHER" in two else "CAN'T TELL"


def own(copies):
    """How far each copy moves by itself."""
    return {c: {k: [float(x["far"][c][k].mean()) for x in copies] for k in SCALINGS} for c in R.CONDITIONS}


def against(old, new, same_copy=False):
    """new minus old, both lists of stage 486's measures, one a copy: stage 486's differences and, for each condition, this stage's word. same_copy: copy by copy; else every new copy against every old one."""
    x, y = mean_of(old), mean_of(new)
    out = R.beside(x, y)
    for c in R.CONDITIONS:
        each = [float(b["far"][c]["standard"].mean() - a["far"][c]["standard"].mean()) for i, b in enumerate(new) for j, a in enumerate(old) if i == j or not same_copy]
        out[c] |= {"stage 486's word": out[c]["word"], "each copy": each, "word": word(out[c], {k: y["far"][c][k].mean() for k in SCALINGS}, each, LINES[c])}
    return out | {"overall": overall(*(out[c]["word"] for c in MAIN))}


def by_number(clean, repeats, public):
    """Before the fixed turn, where number 1 is the strongest shared pattern: how far each number moves over its own distance between two people; the groups' shares of all movement and of the variance between people."""
    k = clean[0].shape[1]
    back = np.linalg.qr(np.random.default_rng(398).standard_normal((k, k)))[0].T
    move, within, between = {}, {}, []
    for v, view in enumerate(A.VIEWS):
        x, size = repeats[v] @ back, (clean[v] @ back).var(0)
        between.append(size / size.sum())
        for c, (idx, *_) in A.grouping(public, view).items():
            own = x[idx].var(1, ddof=1).mean(0)   # half the mean squared distance between two scans of one person
            move.setdefault(c, []).append(own / size), within.setdefault(c, []).append(own / own.sum())
    share = lambda x: {g: float(np.mean(x, 0)[a:b].sum()) for g, (a, b) in GROUPS.items()}
    return {"moves": {c: {g: float(np.mean(x, 0)[a:b].mean()) for g, (a, b) in GROUPS.items()} for c, x in move.items()}, "share of all movement": {c: share(x) for c, x in within.items()},
            "share of the variance between people": share(between)}, {c: np.mean(x, 0) for c, x in move.items()}


def missed(said, asked):
    """The training's error: what the network's answers miss of the formula's numbers, over the spread of those numbers in the same scans."""
    return [float(((s - q) ** 2).mean() / q.var(0).mean()) for s, q in zip(said, asked)]


# --- gates ----------------------------------------------------------------------------------------------------------------------


def agreement_and_reading(codes):
    """Of [T1's, FLAIR's] codes of the 982 people: as stage 491's program works them out, with stage 474's agreement and stage 420's reader."""
    import align474 as M
    import bias304 as F
    import look471
    import read420 as Q

    p = look471.people()
    train, new = np.flatnonzero(~p.held), np.flatnonzero(p.held)
    w, z, at = F.weights(len(new), p.seed), [M.scaled(c, train) for c in codes], np.full(len(p.held), -1)
    far, at[new] = np.empty((2, 2, 2, len(new))), np.arange(len(new))
    for fit, o in p.folds:
        t = np.intersect1d(new, o)
        far[..., at[t]] = M.agreement(z, np.intersect1d(new, fit), t)
    k, m = np.stack([sum(M.gram(c, fit) for c in z) for fit, _ in p.folds]), Q.scaled(p)
    miss, (groups, gw) = F.unread(w, m[p.held], Q.predicted(p, k, np.full(5, 2.0 * z[0].shape[1]), m)[p.held]), Q.P.groups_of()
    return [float(np.mean([1 - (w[0] @ far[0, v, 0]) / (w[0] @ far[0, v, 1]) for v in range(2)])), float(1 - miss[0] @ gw[:253, groups.index(Q.MAIN)])]


def in_order(held, x_new, x_train):
    """The 982 people in the order of people.npz."""
    out = np.empty((len(held), x_new.shape[1]))
    out[held], out[~held] = x_new, x_train
    return out


def apart(there, here):
    """The largest distance between two tables of the same shape; a different word or entry is infinitely far."""
    if isinstance(there, dict):
        return max((apart(x, here[k]) if k in here else np.inf for k, x in there.items()), default=0.0)
    if isinstance(there, str) or isinstance(there, int) and not isinstance(there, bool):
        return 0.0 if there == here else np.inf
    return float(np.abs(np.subtract(there, here)).max())


def published(m):
    """This run's values under the names of stage 486's rescan.json."""
    who = {"original": m["usual"][0], "aligned": m["code"][0], "answers": m["answers"][0]}
    rows = {f"moves for {q}": lambda x, c=c: x["far"][c]["standard"].mean() for c, q in R.CONDITIONS.items()} | {"extra from another scanner, same nine": lambda x: x["extra"]["excess_same_nine"][0].mean()}
    for v in A.VIEWS:
        rows |= {f"moves for a small change of contrast, {v}": lambda x, v=v: x["contrast"][v]["shift"].mean(), f"contrast told (R2), {v}": lambda x, v=v: x["contrast"][v]["told"]}
    rows |= {"mean correlation number by number": lambda x: x["alike"]}
    return {k: {n: float(f(x)) for n, x in who.items()} for k, f in rows.items()}, {k: R.beside(who[a], who[b]) for k, (a, b) in R.PAIRS.items() if {a, b} <= set(who)}


def gate_486(m):
    """Gate 1: stage 486's table and its differences between the usual network, the new one and its answers."""
    there, (values, pairs) = json.loads((STAGES / "stage486/rescan.json").read_text()), published(m)
    pairs = {k: {c: x for c, x in q.items() if c != "told"} for k, q in pairs.items()}   # described there: right or wrong scan by scan, no part of this question
    far = {"values": max(apart(q, {n: there["values"][k][n] for n in q}) for k, q in values.items()), "differences": max(apart(q, there["pairs"][k]) for k, q in pairs.items())}
    return far, max(far.values()) <= 1e-4


def gate(jobs):
    from joblib import Parallel, delayed

    import steady501 as me

    got, told, _ = everything(("held", "train"), jobs)
    held, (*_, public, power) = A.scans.scans()[0]["held"].astype(bool), got["42"]
    m = {n: [R.measure(*got[s][0][n], public, power) for s in SEEDS if n in got[s][0]] for n in ("usual", "code", "answers")}
    codes = {"formula": zip(told["held"], told["train"])} | {f"answers {s}": zip(got[s][0]["answers"][0], got[s][1]) for s in SEEDS}
    out = dict(zip(("1. stage 486 comes back, largest distance", "good 1"), gate_486(m)))
    out["2. agreement and reading in the 272"] = dict(zip(codes, Parallel(n_jobs=min(jobs, 4))(delayed(me.agreement_and_reading)([in_order(held, a, b) for a, b in z]) for z in codes.values())))
    out["good 2"] = apart(KNOWN, out["2. agreement and reading in the 272"]) <= .002
    out["3. what the answers miss of the formula's numbers in the 272, T1 and FLAIR"] = gaps = {s: missed(got[s][0]["answers"][0], told["held"]) for s in SEEDS}
    out["good 3"] = apart({s: MISSED for s in SEEDS}, gaps) <= .03
    a = m["answers"]
    out["moves, the network's three copies"] = {n: own(m[n]) for n in ("answers", "code")}
    brief = lambda p: {c: [p[c]["word"], *p[c]["standard"]] for c in R.CONDITIONS} | {"overall": p["overall"]}
    out["the words where the answer is known"] = {f"answers, copy {SEEDS[j]} minus copy {SEEDS[i]}": brief(against([a[i]], [a[j]])) for i, j in ((0, 1), (0, 2), (1, 2))} | {
        "answers minus code, three copies": brief(against(m["code"], a, True)), "answers minus usual, three copies": brief(against(m["usual"], a))}
    out["good"] = bool(all(out[f"good {i}"] for i in (1, 2, 3)))
    (HERE / "gates.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out, indent=1, default=float), "\nGATES 1 TO 3 PASS" if out["good"] else "\nA GATE FAILS", flush=True)
    return 0 if out["good"] else 1


# --- the run ----------------------------------------------------------------------------------------------------------------------


def table(m, pair, parts, cut, gaps, alike):
    both = {n: mean_of(x) for n, x in m.items()}
    rows = {f"moves for {q}": lambda x, c=c: x["far"][c]["standard"].mean() for c, q in R.CONDITIONS.items()} | {"extra from another scanner, same nine": lambda x: x["extra"]["excess_same_nine"][0].mean()}
    for v in A.VIEWS:
        rows |= {f"moves for a small change of contrast, {v}": lambda x, v=v: x["contrast"][v]["shift"].mean(), f"contrast told (R2), {v}": lambda x, v=v: x["contrast"][v]["told"],
                 f"directions it spreads over, {v}": lambda x, v=v: x["spread"][v]["effective_rank"]}
    rows |= {"mean correlation number by number": lambda x: x["alike"]}
    values = {k: {n: float(f(x)) for n, x in both.items()} for k, f in rows.items()}
    lines = [f"RESULT: {pair['overall']}", "", "measure (the new network: mean of three copies) | " + " | ".join(NAMES[n] for n in both)]
    lines += [f"{k} | " + " | ".join(f"{x:.1f}" if "directions" in k else f"{x:.4f}" for x in v.values()) for k, v in values.items()] + ["", "the network's answers minus the formula"]
    for c, q in R.CONDITIONS.items():
        p = pair[c]
        lines += [f"  {q} ({p['people']}): {p['word']}, {R.g(p['standard'])}, line {LINES[c]:.3f}; copies " + ", ".join(f"{x:+.4f}" for x in p["each copy"])
                  + "; other scalings " + ", ".join(f"{p[k][0]:+.4f}" for k in OTHERS) + f"; stage 486's word {p['stage 486' + chr(39) + 's word']}" + ("" if c in MAIN else " (described)")]
    lines += [f"  extra from another scanner, same nine: {R.g(pair['extra from another scanner, same nine'])}", "  small change of contrast: " + "; ".join(f"{v} {R.g(x)}" for v, x in pair["contrast"].items()),
              "", "which numbers move, before the fixed turn; number 1 is the strongest shared pattern (answers | formula)"]
    for c in MAIN:
        lines += [f"  {R.CONDITIONS[c]}, numbers {g}: move {parts['answers']['moves'][c][g]:.3f} | {parts['formula']['moves'][c][g]:.3f}; share of all movement {parts['answers']['share of all movement'][c][g]:.2f} | "
                  f"{parts['formula']['share of all movement'][c][g]:.2f}; share of the variance between people {parts['answers']['share of the variance between people'][g]:.2f} | {parts['formula']['share of the variance between people'][g]:.2f}" for g in GROUPS]
        lines += [f"  {R.CONDITIONS[c]}: the same numbers move in both, rank correlation {alike[c]:.2f}"]
    lines += ["", "raw numbers that the formula cuts at five spreads: " + "; ".join(f"{k} {100 * x:.2f}%" for k, x in cut.items()),
              "what the answers miss of the formula's numbers (T1, FLAIR): " + "; ".join(f"{k} {x[0]:.3f}, {x[1]:.3f}" for k, x in gaps.items())]
    return values, lines


def run(jobs):
    from scipy.stats import spearmanr

    frozen()
    before = json.loads((HERE / "gates.json").read_text())
    A.require(TRIAL or before["good"], "gates 1 to 3 have not passed")
    got, told, cuts = everything(("held", "changed", "repeats"), jobs)
    *_, public, power = got["42"]
    m = {n: [R.measure(*got[s][0][n], public, power) for s in SEEDS if n in got[s][0]] for n in ("usual", "code", "answers")}
    if not TRIAL:
        A.require(gate_486(m)[1] and apart(before["moves, the network's three copies"], {n: own(m[n]) for n in ("answers", "code")}) < 1e-6, "the networks' numbers are not those of the gates")
    m["formula"] = [R.measure(np.stack(told["held"]), np.stack(told["changed"]), told["repeats"], public, power)]
    pair, described = against(m["formula"], m["answers"]), {f"{NAMES[n]} minus the formula": against(m["formula"], m[n]) for n in ("code", "usual")}
    each = [by_number(got[s][0]["answers"][0], got[s][0]["answers"][2], public) for s in SEEDS]
    mine, moves = by_number(told["held"], told["repeats"], public)
    parts = {"answers": mean_of([x[0] for x in each]), "formula": mine}
    alike = {c: float(spearmanr(np.mean([x[1][c] for x in each], 0), moves[c])[0]) for c in moves}
    who = [np.array([r["set"] + r["condition"] for r in public if r["view"] == v]) for v in A.VIEWS]
    share = lambda x, keep: float(np.mean([np.mean(q[k]) for q, k in zip(x, keep) if k.any()]))
    cut = {"ADNI's 272": float(np.mean([x.mean() for x in cuts["held"]])), "volunteers on six scanners": share(cuts["repeats"], [np.char.startswith(w, "A") for w in who])}
    cut |= {n: share(cuts["repeats"], [w == f"B{k}" for w in who]) for n, k in (("lying still", "standard"), ("slight movement", "headmotion1"), ("strong movement", "headmotion2"))}
    gaps = {n: np.mean([missed(got[s][0]["answers"][i], told[w]) for s in SEEDS], 0).tolist() for n, i, w in (("ADNI's 272", 0, "held"), ("the volunteers' scans", 2, "repeats"))}
    values, lines = table(m, pair, parts, cut, gaps, alike)
    out = {"values": values, "answers minus formula": pair, "described": described, "by number": parts, "by number, rank correlation": alike, "cut at five spreads": cut, "missed": gaps}
    out["own"] = {n: own(x) for n, x in m.items()}
    (HERE / "steady.json").write_text(json.dumps(out, indent=1, default=float, allow_nan=False) + "\n")
    (HERE / "steady.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), "\nSTEADY DONE; it counts once recount501.py agrees", flush=True)
    return 0


if __name__ == "__main__":
    import steady501 as me

    a = sys.argv[1:]
    sys.exit({"gate": me.gate, "run": me.run}[a[0]](int((a[1:] or [5])[0])))
