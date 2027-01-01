"""Stage 322's scorer on made-up people (no real person). Each part is a process of its own.

    python test_graph322.py rule              nodes of mixed widths: the fast rule equals a plain one built on stage 263's test
    python test_graph322.py noise             today's noise: no correction equals the ordinary rule; the right one removes a false link
    python test_graph322.py verdicts          every word of the rules, on made-up shares
    python test_graph322.py world FOLDER      a made-up cluster folder with dated visits, blood draws and PET scans
    python test_graph322.py run FOLDER OUT.json JOBS DRAWS     stage 320's and this stage's scorers on it, and what must come out
"""
import csv
import itertools
import json
import sys
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage320")]
import test_graph320 as T  # noqa: E402  (puts the earlier stages on the path)

import graph320 as G  # noqa: E402
import graph322 as N  # noqa: E402
import score263 as S263  # noqa: E402


def plain(x, y, z, columns, among):
    """The rule as written, one test at a time, with stage 263's test."""
    now = list(among)
    for d in range(G.DEPTH + 1):
        now = [r for r in now if not any(S263.linear_p(x[:, columns[r]], y[:, None], np.column_stack([z, *(x[:, columns[q]] for q in s)])) > G.ALPHA
                                         for s in itertools.combinations([q for q in now if q != r], d))]
    return now


def rule():
    checked = kept = lost = 0
    for seed in range(8):
        rng, regions, k, extra = np.random.default_rng([322, seed]), 6, 4, 2
        x, y, z = T.people(rng, 260, regions, k, pull=(0.5, 1.0)[seed % 2])
        one = np.column_stack([y[:, 0] * 0.5 + rng.standard_normal(260) * y[:, 0].std(), x[:, :4].sum(1) + 2 * rng.standard_normal(260)])
        both, widths = np.column_stack([x, one]), [k] * regions + [1] * extra
        columns = np.split(np.arange(both.shape[1]), np.cumsum(widths)[:-1])
        (first, last, only), = N.graphs(both, y, z, [np.arange(260)], widths, regions)
        for j in range(y.shape[1]):
            for got, among, depth in ((last, range(regions + extra), 3), (only, range(regions), 3)):
                want = plain(both, y[:, j], z, columns, among)
                assert np.flatnonzero(got[j]).tolist() == want, (seed, j, np.flatnonzero(got[j]), want)
                checked, kept, lost = checked + 1, kept + len(want), lost + int(first[j][: len(among)].sum()) - len(want)
        (a, b, c), = N.graphs(x, y, z, [np.arange(260)], [k] * regions, regions)
        (a0, b0, _, _), = G.one(x, y, z, [np.arange(260)], k, False)
        assert (a == a0).all() and (b == b0).all() and (c == b).all()
    assert kept > 20 and lost > 20
    print(f"rule: {checked} outcomes with nodes of mixed widths equal the plain version ({kept} links kept, {lost} explained away); equal widths give stage 320's rule")


def noise():
    rng, same = np.random.default_rng(5), 0
    for seed in range(6):
        x, y, z = T.people(rng, 300, 8, 1)
        today, draws = y[:, 0] + rng.standard_normal(300), N.subsets(300, 5, seed)[:4]
        a = N.noisy_graphs(x, y[:, 1] + today, z, today, draws, 1.0)
        b = N.graphs(x, y[:, [1]], np.column_stack([z, today]), draws, [1] * 8, 8)
        for (p, q, _), (r, s, _) in zip(a, b):
            assert (p == r[0]).all() and (q == s[0]).all()
            same += int(p.sum())
    assert same > 20
    # a region that follows only today's true cognition; today's score is 80% reliable
    n = 6000
    true = rng.standard_normal(n)
    x = np.column_stack([0.7 * true + 0.7 * rng.standard_normal(n), rng.standard_normal((n, 2))])
    today, later, z = true + 0.5 * rng.standard_normal(n), true + 0.4 * rng.standard_normal(n), rng.standard_normal((n, 2))
    link = [np.mean([g[0][0, 0] for g in N.noisy_graphs(x, later, z, today, N.subsets(n, 6)[:20], r)]) for r in (1.0, 0.8)]
    assert link[0] == 1 and link[1] <= 0.1, link
    print(f"noise: without a correction it is the ordinary rule ({same} links equal); a false link through today's noise is there in {link[0]:.0%} of subsets, with the right correction in {link[1]:.0%}")


def verdicts():
    seeds, m = 3, 1 + N.SHUFFLES
    def table(nodes, outcomes, on=(), rows=(0,)):
        s = np.zeros((seeds, outcomes, nodes))
        for r in rows:
            s[:, r, list(on)] = 1.0
        return s.tolist()
    def view(nodes, outcomes, end, before=None, only=None, rows=(0,)):
        return {"before": table(nodes, outcomes, end if before is None else before, rows), "end": table(nodes, outcomes, end, rows), "regions only": table(nodes, outcomes, end if only is None else only, rows)}
    def made(**change):
        o = dict(to=(9,), flair=(9,), noisy=0, beside=(9, 16), without=(9,), control=(9,), before=(9,), end=(9,), less=(9,), less_end=(9,), later_noise=0, scanner=(9,))
        o.update(change)
        links = {"cognition": {v: view(16, 1, (9,)) for v in N.VIEWS}, "new people": {v: view(16, 1, (9,)) for v in N.VIEWS}, "beside all": {"T1": view(22, 1, (9, 19))},
                 "today": {v: view(16, 1, o["control"]) for v in N.VIEWS}, "later, today less reliable": {v: view(16, 1, o["less_end"], o["less"]) for v in N.VIEWS}}
        late = view(16, m + 99, o["end"], o["before"])
        for what in ("end",):
            t = np.array(late[what]); t[:, 1 : 1 + o["later_noise"], 9] = 1; t[:, m + 33 :, 9] = 1; late[what] = t.tolist()
        links["later"] = {"T1": late, "FLAIR": view(16, 1, o["end"], o["before"])}
        links["later, scanner too"], links["cognition, scanner too"] = {"T1": view(16, 1, (), (9,))}, {"T1": view(16, 1, (9,))}
        for name in N.MARKERS:
            t = view(16, m + (144 if name in N.IN else 0), o["to"])
            s = np.array(t["end"]); s[:, 1 : 1 + o["noisy"], 3] = 1
            if name in N.IN:
                for i in range(48):
                    s[:, m + 96 + i, i // 3] = 1
            t["end"] = s.tolist()
            links[f"to {name}"] = {"T1": t, "FLAIR": view(16, 1, o["flair"])}
            links[f"to {name}, scanner too"] = {"T1": view(16, 1, o["scanner"])}
            links[f"beside {name}"] = {v: view(17, 1, o["beside"], only=o["without"]) for v in N.VIEWS}
        return {"people": {"both scans, age, sex and APOE4": 1129, "ten scores": 1000, "new to stage 320": 299, "later scores": 437, "learned from": 563, "trained on": {"ten scores": 724, "later scores": 319}},
                "markers": {**{k: [600, 500, 400] for k in N.MARKERS}, "all": 379}, "links": links, "partial": {v: np.full((3, 16), 0.1).tolist() for v in N.VIEWS}, "later": {"years": [0.8, 2, 2.7, 4, 5], "change, mean and SD": [0.2, 0.5]}}
    v = N.verdicts(made())
    a = v["markers"]["tau"]
    assert (a["regions"], a["firm"], a["to cognition"], a["region's link"], a["planted"], a["read"]) == ([9], [9], True, "stays", {0.04: 0.0, 0.08: 0.0, 0.16: 1.0}, True), a
    assert v["later"]["word"] == "yes, directly" and v["later"]["planted"] == {0.02: 0.0, 0.04: 1.0, 0.08: 1.0} and v["beside all"] == {"regions": [9], "markers": ["tau"]}, v["later"]
    assert a["scanner"] == [] and N.verdicts(made(to=(3, 9), scanner=(3,)))["markers"]["tau"]["scanner"] == [9] and v["later"]["scanner too"] == [True, False] and v["cognition"]["scanner too"] == [9]
    a = N.verdicts(made(beside=(16,), flair=(8,), noisy=6))["markers"]["nfl"]
    assert (a["region's link"], a["firm"], a["read"], a["shuffled"]) == ("explained by the marker", [], False, 6), a
    a = N.verdicts(made(beside=(4,), without=(4,), noisy=5))["markers"]["nfl"]
    assert (a["region's link"], a["to cognition"], a["read"]) == ("too few people to tell", False, True), a
    for change, word in ((dict(end=(4,)), "yes, but no more than other regions"), (dict(less=(), less_end=()), "yes, directly"), (dict(before=(4,), end=(4,)), "no link found"), (dict(control=()), "not read"),
                         (dict(later_noise=6), "not read"), (dict(later_noise=5), "yes, directly")):
        assert N.verdicts(made(**change))["later"]["word"] == word, (change, word)
    better = made()
    better["partial"]["T1"] = np.full((3, 16), -0.1).tolist()
    assert N.verdicts(better)["later"]["word"] == "no link found" and N.verdicts(made(less=(), less_end=()))["later"]["without today's noise"] == [False, False]
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    if out:
        out.write_text(json.dumps(made()))
        N.rules(out, HERE.parent / "stage320" / "homes.json")
    print("verdicts: every word appears where it should")


def world(folder):
    """Stage 320's clear world (each region's code holds its own six factors), given dates and the clinical tables. Cognition follows
    g09, g10 and tau; tau follows g09 and g10; p-tau217 follows g06, NfL g02; amyloid and its blood ratio no region. The scanner moves GFAP
    and g12's code, which have nothing else in common. After the scan cognition worsens with g09. Stage 156's labels are then made from these tables by the project's own loaders."""
    import added_value as V
    import biomarker_graph as BG
    import more_labels as ML
    import region_adni as R
    import score225 as S225

    T.world(folder, "clear")
    adni, rng, more = Path(folder) / "adni", np.random.default_rng(320), np.random.default_rng(322)
    n = sum(T.SIZES.values())
    age, male = rng.standard_normal(n), rng.integers(0, 2, n).astype(float)  # as T.world draws them
    for _ in range(3):
        rng.standard_normal(n)
    own = rng.standard_normal((n, 16, 6))
    bank = adni / "bank_n4_96"
    who = np.concatenate([np.load(bank / f"{s}_ids.npy", allow_pickle=True) for s in T.SIZES]).astype(str)
    split = np.repeat(list(T.SIZES), list(T.SIZES.values()))
    scan = [date(2018, 1, 10) + timedelta(days=int(d)) for d in more.integers(0, 2500, n)]

    def add(path, **columns):
        rows = list(csv.DictReader(open(path, newline="")))
        with open(path, "w", newline="") as f:
            out = csv.DictWriter(f, [*rows[0], *columns])
            out.writeheader()
            out.writerows({**r, **{c: v[i] for c, v in columns.items()}} for i, r in enumerate(rows))

    kind = np.arange(n) % 3  # T.world gives every third person the same scans and phase
    for path in sorted((adni / "stage305" / "joined").glob("R512_s*.npz")):
        with np.load(path, allow_pickle=True) as d:
            held = {k: d[k] for k in d.files}
        shift = more.standard_normal((3, 2, 32))
        for s in T.SIZES:
            held[f"code_{s}"] = held[f"code_{s}"].copy()
            held[f"code_{s}"][:, :, 12 * 32 : 13 * 32] += 1.5 * shift[kind[split == s]].transpose(1, 0, 2).astype(np.float32)
        np.savez(path, **held)

    add(adni / "stage105" / "anchors.csv", t1_date=[d.isoformat() for d in scan])
    add(bank / "manifest.csv", split=split)

    def write(path, header, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            out = csv.writer(f)
            out.writerow(header)
            out.writerows(rows)

    unknown, e4 = more.random(n) < 0.19, more.integers(0, 3, n)
    born = [d - timedelta(days=365.25 * (73 + 7 * a)) for d, a in zip(scan, age)]
    write(adni / "stage112b" / "demographics.csv", ["PTID", "PTGENDER", "PTDOB", "PTEDUCAT"], [[s, 1 if m else 2, f"{b.month:02d}/{b.year}", 16] for s, m, b in zip(who, male, born)])
    write(adni / "stage112b" / "apoe.csv", ["PTID", "GENOTYPE"], [[s, ("3/3", "3/4", "4/4")[e]] for s, e, u in zip(who, e4, unknown) if not u])
    pull = lambda r: own[:, r] @ np.random.default_rng([9, r]).standard_normal(6) / np.sqrt(6)  # noqa: E731
    unit = lambda v: (v - v.mean()) / v.std()  # noqa: E731
    tau = 0.45 * pull(9) + 0.45 * pull(10) + 0.3 * age + 0.3 * e4 + 0.6 * more.standard_normal(n)
    true = unit(0.4 * age + 0.5 * pull(9) + 0.5 * pull(10) + 0.5 * unit(tau) + 0.6 * more.standard_normal(n))
    pace = 0.10 + 0.22 * pull(9) + 0.12 * more.standard_normal(n)  # a year
    tests = {k: [] for k in ("mmse", "adas", "cdr", "faq", "moca", "neurobat", "diagnosis", "gds")}
    comes, tested = more.random(n) < 0.45, more.random(n) > 0.12
    for i, s in enumerate(who):
        days = [-400, int(more.integers(-90, 90))] + ([370, int(more.integers(500, 1800)), 2400] if comes[i] else [])
        for d in days:
            if not tested[i] and abs(d) < 200:
                continue
            c, when = true[i] + pace[i] * max(d, 0) / 365.25, (scan[i] + timedelta(days=d)).isoformat()
            e = lambda: 0.35 * more.standard_normal()  # noqa: E731
            tests["mmse"].append([s, when, f"{np.clip(24 - 1.5 * (c + e()), 0, 30):.3f}"])
            tests["adas"].append([s, when, f"{30 + 5 * (c + e()):.3f}"])
            tests["cdr"].append([s, when, f"{8 + 1.2 * (c + e()):.3f}"])
            tests["faq"].append([s, when, f"{20 + 3 * (c + e()):.3f}"])
            tests["moca"].append([s, when, f"{24 - 2 * (c + e()):.3f}"])
            word = c + e()
            tests["neurobat"].append([s, when, *(f"{12 - 1.2 * word + 0.1 * j:.3f}" for j in range(5)), f"{14 - 2 * (c + e()):.3f}", f"{15 - 2 * (c + e()):.3f}", f"{28 - 3 * (c + e()):.3f}", f"{np.exp(4.5 + 0.3 * (c + e())):.3f}"])
            tests["diagnosis"].append([s, when, 1 + i % 3])
            tests["gds"].append([s, when, 2])
    tables = adni / "stage146" / "tables"
    head = {"mmse": ["MMSCORE"], "adas": ["TOTAL13"], "cdr": ["CDRSB"], "faq": ["FAQTOTAL"], "moca": ["MOCA"], "gds": ["GDTOTAL"], "diagnosis": ["DIAGNOSIS"],
            "neurobat": [*(f"AVTOT{j}" for j in range(1, 6)), "AVDEL30MIN", "LDELTOTAL", "CATANIMSC", "TRABSCOR"]}
    for name, rows in tests.items():
        dates = ["PTID", "EXAMDATE" if name == "diagnosis" else "VISDATE"]
        write((adni / "stage115" / "mmse.csv") if name == "mmse" else tables / f"{name}.csv", dates + head[name], rows)
    write(tables / "csf.csv", ["PTID", "EXAMDATE", "ABETA42", "ABETA40", "TAU", "PTAU"], [[who[0], scan[0].isoformat(), 900, 9000, 200, 20]])
    write(tables / "demographics.csv", ["PTID", "PTHAND", "PTETHCAT", "PTRACCAT"], [[s, 1, 2, 5] for s in who])
    near = lambda i: (scan[i] + timedelta(days=int(more.integers(-150, 150)))).isoformat()  # noqa: E731
    flat = lambda: 0.3 * age + 0.5 * e4 + more.standard_normal(n)  # noqa: E731
    blood, half, amyloid = more.random(n) < 0.72, more.random(n) < 0.75, flat()
    ratio, ptau, nfl, gfap = 0.09 - 0.008 * unit(flat()), 0.55 * pull(6) + 0.3 * flat(), 0.6 * pull(2) + 0.3 * flat(), 0.9 * (kind - 1) + 0.6 * flat()
    write(adni / "stage115" / "upenn_plasma.csv", ["PTID", "EXAMDATE", "pT217_F", "AB42_AB40_F", "NfL_Q", "GFAP_Q"],
          [[who[i], near(i), np.exp(-1.6 + 0.5 * ptau[i]), ratio[i], np.exp(2.9 + 0.4 * nfl[i]) if half[i] else -4, np.exp(5 + 0.4 * gfap[i]) if half[i] else -4] for i in range(n) if blood[i]])
    write(tables / "tau_pet.csv", ["PTID", "SCANDATE", "TRACER", "qc_flag", "META_TEMPORAL_SUVR", "CTX_ENTORHINAL_SUVR"],
          [[who[i], near(i), "FTP" if i % 20 else "MK6240", 2 if i % 25 else 0, np.exp(0.2 + 0.1 * tau[i]), 1.2] for i in range(n) if more.random() < 0.6])
    write(adni / "stage173" / "tables" / "UCBERKELEY_AMY_6MM_10Dec2026.csv", ["PTID", "SCANDATE", "qc_flag", "CENTILOIDS"], [[who[i], near(i), 2 if i % 30 else 1, 20 + 35 * amyloid[i]] for i in range(n) if more.random() < 0.8])

    # stage 156's labels from these tables, as its own prepare() makes them
    with np.load(adni / "stage156" / "work" / "inputs.npz") as d:
        kept = {k: d[k] for k in ("z", "acq")}
    a = SimpleNamespace(bank=str(bank), anchors=str(adni / "stage105" / "anchors.csv"), manifest=str(bank / "manifest.csv"), freesurfer=str(adni / "stage138" / "freesurfer.csv"), adni=str(adni))
    subjects = subjects_of(a)
    vals, _ = V.clinical(a.anchors, a.manifest, adni / "stage112b" / "demographics.csv", adni / "stage112b" / "apoe.csv", adni / "stage115" / "upenn_plasma.csv", adni / "stage115" / "mmse.csv")
    main = BG.main_subjects(a.anchors, a.manifest)
    more_, _ = ML.targets(tables, {s: main[s] for s in subjects if s in main})
    labels = [[{**more_.get(s, {}), **vals.get(s, {})}.get(k, np.nan) for k in R.STEP_C_LABELS] for s in subjects]
    base = [[vals.get(s, {}).get("age", np.nan), vals.get(s, {}).get("male", np.nan)] for s in subjects]
    np.savez(adni / "stage156" / "work" / "inputs.npz", **kept, labels=np.array(labels, float), base=np.array(base, float))
    names, complete, _, _ = S225.clinical_table(np.array(labels, float), list(R.STEP_C_LABELS), np.array(base, float))
    (adni / "stage225" / "score.json").write_text(json.dumps({"clinical": {"kept": list(names), "subjects": int(complete.sum())}}))
    print(f"WORLD: {len(subjects)} as stage 156 keeps them, {int(complete.sum())} with the clinical variables {list(names)}")


def subjects_of(a):
    """Stage 156's people, as stage 320's cohort lists them."""
    from unittest import mock

    import adni_anchors as A
    import score179 as SX

    ids = {s: np.load(Path(a.bank) / f"{s}_ids.npy", allow_pickle=True).astype(str) for s in T.SIZES}
    split = ids["train"], np.concatenate([ids["val"], ids["test"]])
    unused = dict.fromkeys(("exports156", "ae96", "ae96_untrained", "floors", "stage150"), "nothing")
    with mock.patch.object(A, "representations", lambda *_: ({}, split)):
        return SX.subjects_156(SimpleNamespace(bank=a.bank, anchors=a.anchors, manifest=a.manifest, freesurfer=a.freesurfer, **unused))[0]


def run(folder, out, jobs, draws):
    G.DRAWS = N.DRAWS = int(draws)
    adni = Path(folder) / "adni"
    a = SimpleNamespace(adni=str(adni), anchors=str(adni / "stage105" / "anchors.csv"), manifest=str(adni / "bank_n4_96" / "manifest.csv"), freesurfer=str(adni / "stage138" / "freesurfer.csv"), jobs=int(jobs),
                        homes=str(HERE.parent / "stage320" / "homes.json"), measure_names=str(HERE.parent / "stage138" / "measure_names.json"))
    ref = adni / "stage320" / "score.json"
    if not ref.exists():
        ref.parent.mkdir(exist_ok=True)
        every, G.VARIANTS = G.VARIANTS, {k: G.VARIANTS[k] for k in ("R", "FLAIR")}
        G.score(str(ref), a)
        G.VARIANTS = every
    N.score(out, a)
    N.rules(out, a.homes, out.replace(".json", ".txt"))
    v = N.verdicts(json.loads(Path(out).read_text()))
    regions = {k: m["regions"] for k, m in v["markers"].items()}
    assert set(regions["tau"]) >= {9, 10} and regions["ptau217"] == [6] and regions["nfl"] == [2] and not regions["amyloid"] and not regions["ab42_40"], regions
    assert regions["gfap"] == [12] and v["markers"]["gfap"]["scanner"] == [12] and not any(m["scanner"] for k, m in v["markers"].items() if k != "gfap"), {k: m["scanner"] for k, m in v["markers"].items()}
    assert v["markers"]["tau"]["to cognition"] and not v["markers"]["amyloid"]["to cognition"], v["markers"]["tau"]
    assert v["later"]["word"].startswith("yes") and v["new people"]["T1"]["before"], v["later"]
    print("run: every region and marker that drives something in the made-up world is found, the ones that do not are not, and the link the scanner makes is named as such")


if __name__ == "__main__":
    {"rule": rule, "noise": noise, "verdicts": verdicts, "world": world, "run": run}[sys.argv[1]](*(sys.argv[2:] if sys.argv[1] in ("world", "run") else ()))
