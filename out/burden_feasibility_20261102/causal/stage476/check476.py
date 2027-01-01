"""Stage 476 (RULES.md): the check without training, and the scoring of the one network. Processor only; files with one row a person stay in O on the cluster.
  python check476.py make|inner|reads|protocol|count|rule O --adni A [--jobs J]          the check
  python check476.py codes O --adni A   (then reads, protocol, count)   netrule O        the trained network"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

import align474 as M
import layers409 as L
import levels_real418 as J
import local418 as D
import look418 as K
import pairs476 as P
import read384 as Q
import read406 as V
import score418u as U
import shared418 as S

HERE, HOWS, N = Path(__file__).resolve().parent, J.HOWS, L.N
SETS = {"P": "attempt 25's numbers (edges and blobs, the 256 loudest)", "F": "random filters, the pairs choose", "I": "inner layer, the pairs choose", "H": "edges and blobs, the pairs choose", "L": "random filters, the 256 loudest", "F2": "random filters, second draw, the pairs choose"}
RUN = "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_aeenc_scanonly_s42"
CODES = {"shared": "attempt 25 (shared part of its own detail)", "plain": "plain match", "big": "small matches and plain match", "detail": "own detail and plain match"}
FILES = {"shared": ("stage418p", "aimlocal418_small256w0_shared_"), "plain": ("stage333", ""), "big": ("stage420", "own256w4_"), "detail": ("stage418p", "aimlocal418_small256w0_")}
SAVED = {"shared": ("s42", .319, 101.2), "plain": ("c42", None, 83.7), "big": (None, None, 72.0), "detail": ("q42", None, 99.0)}   # its name in stage418u, reading, stage 474's count
STEP = int(os.environ.get("S476_STEP", 20000))   # only a rehearsal on made-up scans sets it
MORE, WORSE, FAR, BETTER, CLEAR = 1.10, -.005, -.015, .015, .010
plain_svd = np.linalg.svd


def svd(a, full_matrices=True, compute_uv=True, **k):
    """numpy's, and where it gives up the slower steady routine."""
    try:
        return plain_svd(a, full_matrices=full_matrices, compute_uv=compute_uv, **k)
    except np.linalg.LinAlgError:
        from scipy.linalg import svd as slow

        return slow(a, full_matrices=full_matrices, compute_uv=compute_uv, lapack_driver="gesvd")


np.linalg.svd = svd


def stop(why):
    raise SystemExit(f"A CHECK FAILS: {why}")


def start(O, A):
    """Stage 418's people and own parts (links), checked."""
    for folder in ("local", "reads", "bias"):
        (O / folder).mkdir(parents=True, exist_ok=True)
    for f in ("people.npz", "own.npz", "wmh.npy"):
        if not (O / "local" / f).exists():
            (O / "local" / f).symlink_to((A / "stage418u/local" / f).resolve())
    p, K.N_FIT = Q.people_of(O, "all"), N
    ids = np.load(A / "stage384/ids.npy").astype(str)
    new = p.rows[p.held]
    others = np.setdiff1d(np.arange(N, len(ids)), new)
    if (not os.environ.get("S476_TRIAL") and (N, len(new)) != (1121, 272)) or new.min() < N or len(set(ids)) != len(ids) or len(others) < 20:
        stop(f"people: {N}, {len(new)}, {len(others)}")
    return p, ids, others


def note(O, **more):
    f = O / f"gates_{sys.argv[1]}.json"   # one file a step: two steps run side by side
    now = json.loads(f.read_text()) if f.exists() else {}
    f.write_text(json.dumps(now | more, indent=1, default=float))


def keep(O, name, both, p):
    """A set's numbers of everybody (a row a person) and their products for the reader, at natural size."""
    both = L.turned([np.asarray(y, np.float64) for y in both])
    if not all(np.isfinite(y).all() for y in both):
        stop(f"{name} is not finite")
    np.savez(O / f"local/set_{name}.npz", t1=both[0], flair=both[1])
    J.save(O, name, both, p)


def paired(O, name, both, p, others=None):
    got = P.choose(both, N, others, say=lambda line: L.say(name, line))
    told, turn = P.ask(both, N, got)
    s, k = got["strength"], told[0].shape[1]
    note(O, **{f"pairs, {name}": {"held back": got["alpha"], "at an end": got["edge"], "shared in people left out": max(got["count"]), "kept": k, "strengths above .5": int((s > .5).sum()), "above .2": int((s > .2).sum()),
                                  "numbers that hold 90% of the strength": int(np.searchsorted(np.cumsum(s**2) / (s**2).sum(), .9) + 1)}})
    if got["edge"] == "high":
        stop(f"{name}: the penalty is at its upper end")
    keep(O, name, told, p)
    return turn


def for_card(O, A, name, ids, both, turn, xs, extra, scans):
    """What the training needs (no person's values), and the check that the card's version gives the same numbers."""
    fixed = {}
    for v, (x, b, w) in enumerate(zip(xs, both, turn)):
        fixed |= {f"{k}_{v}": y for k, y in {**extra[v], "middle": b["middle"].astype(np.float32), "matrix": P.matrix(x, N, b, w)}.items()}
    path = O / f"asked_{name}.npz"
    np.savez(path.with_name(f".{path.name}"), ids=hashlib.sha256("\n".join(ids[:N]).encode()).hexdigest(), **fixed)
    os.replace(path.with_name(f".{path.name}"), path)
    import torch

    few, told = np.linspace(0, N - 1, 20).astype(int), {}
    for v, m in enumerate(P.load(path)[0]):
        mine, want = m(torch.from_numpy(np.asarray(scans[v][few], np.float32))[:, None]).numpy(), both[v]["z"][few] @ turn[v]
        r = [float(np.corrcoef(a, b)[0, 1]) for a, b in zip(mine.T, want.T)]
        told[L.VIEWS[v]] = {"lowest r": min(r), "largest gap": float(np.abs(mine - want).max())}
    note(O, **{f"the card's version, {name}": told})
    if not min(x["lowest r"] for x in told.values()) >= .99:
        stop(f"{name}: the version for the card gives other numbers")


def make(a):
    import random418 as R

    O, A = a.o, a.adni
    p, ids, others = start(O, A)
    with np.load(A / "stage418p/targets_local.npz") as d, np.load(A / "stage418p/shared_local.npz") as e:
        if not str(d["ids"]) == str(e["ids"]) == hashlib.sha256("\n".join(ids[:N]).encode()).hexdigest():
            stop("attempt 25's numbers are of other people")
        x, half = np.concatenate([d["train"], d["rest"]]).astype(float), d["train"].shape[1] // 2
        old = [x[:, v * half:(v + 1) * half] @ e[f"w_{v}"] + e[f"b_{v}"] for v in range(2)]
    if abs(np.mean([y[:N].var(0).mean() for y in old]) - 1) > .02:
        stop("attempt 25's numbers do not have spread 1")
    note(O, people={"training": N, "scored": int(p.held.sum()), "neither": len(others)})
    keep(O, "P", old, p)
    scans = J.scans(A, "bank_n4_96")
    shape, vox = scans[0].shape[1:], K.flat(scans)
    seen, scaled = [], D.T.scaled

    def noted(y):
        mean, sd = y[:N].mean(0, dtype=np.float64), y[:N].std(0, dtype=np.float64)
        seen.append((mean, np.maximum(sd, np.percentile(sd, K.LOW))))
        return scaled(y)

    hand = [P.places(D.seven(at, y, shape, own=False), N) for at, y in vox]
    paired(O, "H", hand, p)
    del hand
    L.say("edges and blobs done")
    D.T.scaled, one, two, extra = noted, [], [], []
    for at, y in vox:
        seen.clear()
        m = R.maps(at, y, shape, {"r1": (1, True), "r2": (2, True)})
        extra.append(dict(kind="random", shape=np.array(shape), brain=at[K.spreads(y)[0]], filters=R.filters(1), average=np.concatenate([q for q, _ in seen[:13]]), spread=np.concatenate([q for _, q in seen[:13]])))
        one.append(m.pop("r1")), two.append(P.places(m.pop("r2"), N))
        L.say("random filters of one scan type done")
    D.T.scaled = scaled
    paired(O, "F2", two, p)
    del two
    both = [P.places(y, N) for y in one]
    loud = [b["z"][:, :256] / b["z"][:N, :256].std(0) for b in both]   # attempt 25's way: the 256 loudest at spread 1, one line to the other scan's
    told = []
    for v in range(2):
        w, b, *_ = S.line(loud[v][:N], loud[1 - v][:N])
        y = loud[v] @ w + b
        told.append(y / np.sqrt(y[:N].var(0).mean()))
    keep(O, "L", told, p)
    turn = paired(O, "F", both, p)
    for_card(O, A, "F", ids, both, turn, one, extra, scans)
    print("MADE P, H, L, F, F2", flush=True)


def inner(a):
    import torch

    O, A = a.o, a.adni
    p, ids, others = start(O, A)
    file = A / f"stage333/exports/{RUN.format('')}_step{STEP:05d}.npz"
    code, who = Q.code_file(file)
    if not np.array_equal(np.concatenate(who), ids):
        stop("the first network's code is of other people")
    state = torch.load(A / "runs" / RUN.format("") / f"model_{STEP:05d}.pt", map_location="cpu")
    if state["step"] != STEP:
        stop("another step")
    scans, labels = J.scans(A, "bank_n4_96"), np.load(A / "stage212/parcels212.npz")["GEO256"]
    import local415

    share, xs, extra, gap = torch.as_tensor(local415.shares(labels), dtype=torch.float32), [], [], []
    for v, prefix in enumerate(("encoder.net.", "encoder_v1.net.")):
        weights = {k.removeprefix(prefix): w for k, w in state["model"].items() if k.startswith(prefix)}
        net, out, mine = U.network(weights), [], []
        with torch.no_grad():
            for i in range(0, len(scans[v]), 16):
                eight = net[:4](torch.from_numpy(np.asarray(scans[v][i:i + 16], np.float32))[:, None])
                out.append((eight.flatten(2) @ share.T).transpose(1, 2).flatten(1).numpy())
                mine.append(net[4:](eight).numpy())
        gap.append(float((np.abs(np.concatenate(mine) - code[v]) / np.maximum(code[v].std(0), 1e-12)).max()))
        x = np.concatenate(out)
        mean, sd = x[:N].mean(0, dtype=np.float64), x[:N].std(0, dtype=np.float64)
        sd = np.maximum(sd, np.percentile(sd, K.LOW))
        xs.append(np.clip((x - mean) / sd, -K.CUT, K.CUT).astype(np.float32))
        extra.append(dict(kind="inner", shape=np.array(scans[v].shape[1:]), average=mean, spread=sd, share=share.numpy(), w0=weights["0.weight"].numpy(), b0=weights["0.bias"].numpy(), w1=weights["2.weight"].numpy(), b1=weights["2.bias"].numpy()))
        L.say("inner layer of one scan type done")
    note(O, **{"the first network gives its saved code within (of a number's spread)": max(gap), "inner layer's numbers": xs[0].shape[1]})
    if not max(gap) <= 1e-2:
        stop(f"the first network gives its saved code only within {gap}")
    both = [P.places(x, N) for x in xs]
    turn = paired(O, "I", both, p, others)
    for_card(O, A, "I", ids, both, turn, xs, extra, scans)
    print("MADE I", flush=True)


def codes(a):
    """The finished networks' codes, and the new one's if --net gives its file."""
    O, A = a.o, a.adni
    p, ids, _ = start(O, A)
    files = {k: A / folder / "exports" / f"{RUN.format(tag)}_step{STEP:05d}.npz" for k, (folder, tag) in FILES.items()}
    if a.net:
        files["new"] = a.net
    for k, f in files.items():
        code, who = Q.code_file(f)
        if not np.array_equal(np.concatenate(who), ids) or code.shape[2] != 512 or not np.isfinite(code).all():
            stop(f"{k}: a code of other people, another size, or not finite")
        np.savez(O / f"local/set_{k}.npz", t1=code[0], flair=code[1])
        J.save(O, k, list(code), p)
    print("CODES", *files, flush=True)


# --- scoring ----------------------------------------------------------------------------------------------------------


def names(O):
    return sorted(f.stem.removeprefix("set_") for f in (O / "local").glob("set_*.npz"))


def numbers(O, name):
    with np.load(O / f"local/set_{name}.npz") as d:
        return [d["t1"].astype(np.float64), d["flair"].astype(np.float64)]


def read_one(O, name, how):
    D.SETS[name] = [name]
    D.read_one(O, name, how)


def reads(a):
    from joblib import Parallel, delayed

    import check476 as me

    todo = [(n, h) for n in names(a.o) for h in HOWS]
    Parallel(n_jobs=a.jobs)(delayed(me.read_one)(a.o, *t) for t in todo)
    print("READS", len(todo), flush=True)


def shared(both, p, w):
    """Stage 474's count in every resample of the new people: pairs found on the reader's training people, penalties from new people of the other folds, correlations in the fold's own."""
    train, new = np.flatnonzero(~p.held), np.flatnonzero(p.held)
    at, z, r = np.full(len(p.held), -1), [M.scaled(x, train) for x in both], []
    at[new] = np.arange(len(new))
    for fit, o in p.folds:
        s, t = M.Step(z, train, np.intersect1d(new, fit)), np.intersect1d(new, o)
        x, y, q = z[0][t] @ s.scores[0], z[1][t] @ s.scores[1], w[:, at[t]]
        n = np.maximum(q.sum(1), 1)[:, None]
        mx, my = q @ x / n, q @ y / n
        vx, vy = q @ x**2 / n - mx**2, q @ y**2 / n - my**2
        some = (vx > 1e-9 * vx[0]) & (vy > 1e-9 * vy[0])   # a resample of very few people can leave no spread: then nothing is shared
        r.append(np.where(some, (q @ (x * y) / n - mx * my) / np.sqrt(np.where(some, vx * vy, 1)), 0))
    r = np.maximum(np.mean(r, 0), 0)
    return (r**2).sum(1), (r[0] > .5).sum()


def count_one(O, name):
    import bias304 as F

    path = O / f"local/count_{name}.npz"
    if path.exists():
        return
    os.sched_setaffinity(0, range(os.cpu_count()))
    p = Q.people_of(O, "all")
    w, both = F.weights(int(p.held.sum()), p.seed), [x[p.rows] for x in numbers(O, name)]
    new = np.flatnonzero(p.held)
    far, at = np.empty((2, 2, 2, len(new))), np.full(len(p.held), -1)
    at[new] = np.arange(len(new))
    for fit, o in p.folds:
        t = np.intersect1d(new, o)
        far[..., at[t]] = M.agreement(both, np.intersect1d(new, fit), t)
    c, half = shared(both, p, w)
    agree = np.mean([[1 - (w @ far[i, v, 0]) / (w @ far[i, v, 1]) for v in range(2)] for i in range(2)], 1)
    np.savez(path, count=c, half=half, agree=agree, size=both[0].shape[1])
    print("COUNTED", name, flush=True)


def count(a):
    from joblib import Parallel, delayed

    import check476 as me

    Parallel(n_jobs=a.jobs)(delayed(me.count_one)(a.o, n) for n in names(a.o))
    print("COUNTS", len(names(a.o)), flush=True)


def protocol(a):
    """How well the scan's protocol is told from T1's or FLAIR's numbers alone (new people, five folds)."""
    O = a.o
    np.savez(O / "local/new_people.npz", **{f"{n}_{v}": x[N:] for n in names(O) for v, x in enumerate(numbers(O, n))})
    D.LABELS = ("t1_protocol", "flair_protocol")
    D.scanner(a)


# --- the words --------------------------------------------------------------------------------------------------------


def moved(d):
    """[value, low, high]; the interval's middle is moved to the value found (a resample repeats people, which lifts every squared correlation)."""
    lo, hi = np.percentile(d[1:] - d[1:].mean() + d[0], (2.5, 97.5))
    return [float(d[0]), float(lo), float(hi)]


def table(O, which):
    import all371 as X

    main = X.weights(X.COUNTS)
    faint = np.isin(X.NAMES, json.loads((HERE / "groups419.json").read_text())["groups"]["faint"])
    zero, ten = np.zeros(253), np.zeros(10)
    columns = {"read": np.r_[main, zero, ten], "own": np.r_[zero, main, ten], "faint": np.r_[zero, faint / faint.sum(), ten]}
    out = {}
    for n in which:
        r = {h: 1 - np.load(O / f"reads/{n}_{h}.npy") for h in HOWS}
        if not all(np.isfinite(x).all() for x in r.values()):
            stop(f"{n}: a reading is not finite")
        with np.load(O / f"local/count_{n}.npz") as d:
            out[n] = {"count": d["count"], "above .5": int(d["half"]), "agree": d["agree"][0], "agree 64": d["agree"][1], "size": int(d["size"])}
        out[n] |= {"read": r["side"] @ columns["read"], "T1": r["T1"] @ columns["read"], "FLAIR": r["FLAIR"] @ columns["read"], "own": r["side"] @ columns["own"], "faint": r["side"] @ columns["faint"]}
        if not all(np.isfinite(np.asarray(v, float)).all() for v in out[n].values()):
            stop(f"{n}: a count, agreement or reading is not finite")
    return out


def against(x, y):
    return {"count": moved(x["count"] - y["count"]), "times": float(x["count"][0] / y["count"][0]), **{k: [float(q) for q in V.ends(x[k] - y[k])] for k in ("read", "T1", "FLAIR", "own", "faint")}, **{k: moved(x[k] - y[k]) for k in ("agree", "agree 64")}}


def more(d):
    return d["times"] >= MORE and d["count"][1] > 0


def no_worse(d):
    return d["read"][0] >= WORSE and d["read"][1] > FAR


def passed(vs):
    """vs: F and I against P, I against F -> who is trained."""
    ok = [k for k in "FI" if more(vs[k]) and no_worse(vs[k])]
    if len(ok) < 2:
        return ok[0] if ok else None
    d, back = vs["I against F"], vs["F against I"]
    reads_better, shares_better = d["read"][0] >= CLEAR and d["read"][1] > 0, more(d)
    f_reads, f_shares = back["read"][0] >= CLEAR and back["read"][1] > 0, more(back)
    return "I" if (reads_better and not f_shares) or (shares_better and not f_reads) else "F"


def verdict(d):
    """The trained network against attempt 25."""
    shares = more(d)
    reading = "READS BETTER" if d["read"][0] >= BETTER and d["read"][1] > 0 else "READS WORSE" if d["read"][0] < WORSE and d["read"][2] < 0 else "READS NO WORSE" if no_worse(d) else "CAN'T TELL"
    worth = reading == "READS BETTER" or (shares and reading == "READS NO WORSE")
    return ["SHARES MORE" if shares else "DOES NOT SHARE MORE", reading, "WORTH TWO MORE COPIES" if worth else "NO GAIN: attempt 25 stays"]


def lines_of(t, words, told):
    f = lambda v: f"{v[0]:.3f}"
    out = ["set | numbers | shared (stage 474's count), pairs above .5 | read, both scans; T1; FLAIR | own parts; faintest third | agreement, all; 64 directions | T1 protocol told, T1; FLAIR protocol, FLAIR"]
    for n, x in t.items():
        s = (told["t1_protocol"]["sets"][n]["T1"], told["flair_protocol"]["sets"][n]["FLAIR"]) if told else (np.nan, np.nan)
        out.append(f"{n}: {words.get(n, n)} | {x['size']} | {x['count'][0]:.1f}, {x['above .5']} | {f(x['read'])}; {f(x['T1'])}; {f(x['FLAIR'])} | {f(x['own'])}; {f(x['faint'])} | {f(x['agree'])}; {f(x['agree 64'])} | {s[0]:.2f}; {s[1]:.2f}")
    return out


def said(name, d):
    f3 = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    return f"{name}: shared x{d['times']:.2f}, {d['count'][0]:+.1f} [{d['count'][1]:+.1f}, {d['count'][2]:+.1f}]; read {f3(d['read'])}; T1 {f3(d['T1'])}; FLAIR {f3(d['FLAIR'])}; own {f3(d['own'])}; faint {f3(d['faint'])}; agreement {f3(d['agree'])}; 64 directions {f3(d['agree 64'])}"


def scanner_of(O):
    return json.loads((O / "scanner.json").read_text()) if (O / "scanner.json").exists() else None


def gate(O, A, t):
    """The networks that were scored before come out as they did."""
    far = {}
    for k, (name, read, shared_was) in SAVED.items():
        if name and (A / f"stage418u/reads/{name}_side.npy").exists():
            far[f"{k}, reading"] = max(float(np.abs(np.load(A / f"stage418u/reads/{name}_{h}.npy")[:, :506] - np.load(O / f"reads/{k}_{h}.npy")[:, :506]).max()) for h in HOWS)
        if read is not None:
            far[f"{k}, reading against {read}"] = abs(float(t[k]["read"][0]) - read)
        far[f"{k}, count against {shared_was}"] = abs(float(t[k]["count"][0]) - shared_was)
    note(O, **{"scored before": far})
    if not os.environ.get("S476_TRIAL") and not all(v <= (1 if "count" in k else .002) for k, v in far.items()):
        stop(f"networks scored before come out differently: {far}")
    return far


def write(O, name, lines, data):
    (O / f"{name}.json").write_text(json.dumps(data, indent=1, default=float))
    (O / f"{name}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def rule(a):
    O = a.o
    t, told = table(O, [*SETS, *CODES]), scanner_of(O)
    far = gate(O, a.adni, t)
    vs = {k: against(t[k], t["P"]) for k in SETS if k != "P"} | {"I against F": against(t["I"], t["F"]), "F against I": against(t["F"], t["I"]), "H against L": against(t["H"], t["L"]), "F against L": against(t["F"], t["L"])}
    who = passed(vs)
    word = {k: ("PASSES" if more(vs[k]) and no_worse(vs[k]) else "DOES NOT PASS") + f" (shares at least 10% more: {'yes' if more(vs[k]) else 'no'}; reads no worse: {'yes' if no_worse(vs[k]) else 'no'})" for k in "FI"}
    lines = [f"F, {SETS['F']}: {word['F']}", f"I, {SETS['I']}: {word['I']}", f"TRAIN {who}" if who else "STOP: nothing is trained", "", *lines_of(t, SETS | CODES, told), "", "against P unless said"] + [said(k, d) for k, d in vs.items()] + ["", "gates: " + json.dumps({k: v for g in sorted(O.glob("gates_*.json")) for k, v in json.loads(g.read_text()).items()}, default=float)]
    write(O, "rule", lines, {"train": who, "against": vs, "scored before": far, "values": {n: {k: float(np.ravel(v)[0]) for k, v in x.items()} for n, x in t.items()}, "protocol": told})
    print("RULE DONE", flush=True)


def netrule(a):
    O = a.o
    t, told = table(O, ["new", *CODES]), scanner_of(O)
    far = gate(O, a.adni, t)
    vs = {k: against(t["new"], t[k]) for k in CODES}
    lines = ["; ".join(verdict(vs["shared"])), "", *lines_of(t, {"new": "the new network"} | CODES, told), "", "the new network against"] + [said(CODES[k], d) for k, d in vs.items()]
    write(O, "netrule", lines, {"words": verdict(vs["shared"]), "against": vs, "scored before": far, "values": {n: {k: float(np.ravel(v)[0]) for k, v in x.items()} for n, x in t.items()}, "protocol": told})
    print("NETRULE DONE", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("make", "inner", "codes", "reads", "protocol", "count", "rule", "netrule"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--net", type=Path)
    q.add_argument("--jobs", type=int, default=16)
    a = q.parse_args()
    a.o.mkdir(parents=True, exist_ok=True)
    K.free()
    import check476

    getattr(check476, a.what)(a)
