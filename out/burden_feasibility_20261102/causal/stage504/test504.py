"""Stage 504: the parts that are new, on made-up numbers.   python test504.py   (paths: env504.sh). The rest is rehearsed as a whole (trial504.sh, export/test_export463.py)."""
import importlib.util
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import score425 as S

rng, ok, HERE = np.random.default_rng(504), [], Path(__file__).resolve().parent


def right(name, good, what=""):
    ok.append(bool(good))
    print(("ok   " if good else "WRONG ") + name, what, flush=True)


# the second program opens the list of people when it is loaded
here, names = Path(tempfile.mkdtemp()), [x for g in S.GROUPS for x in S.LIST[g]]
m = 200
np.savez(here / "people.npz", rows=np.arange(m), study=np.repeat(np.arange(4), 50), y=rng.normal(size=(m, len(names))), head=rng.normal(size=m), use=np.ones(len(names), bool), more=1 + .01 * rng.normal(size=(m, 2)), who_file="made up")
(here / "stage384").mkdir()
np.save(here / "stage384/ids.npy", np.array([f"made{i}" for i in range(30)]))
sys.argv = ["", str(here), str(here), str(here)]
import recount504 as Z
import score504 as F

READ, OTHER, TRIPS, SEEDS = F.READ, F.OTHER, F.TRIPS, F.SEEDS


# --- two codes at the same agreement: either of them may be the one that takes the step
def path(agree, read, noise=.004):
    """A code's points along the step: agreement rises, reading falls; 1 + 1,000 draws."""
    shift = rng.normal(0, noise, 1001)
    return [{"agree": agree + (.9 - agree) * t / (t + 1) + shift, READ: read - .03 * t + rng.normal(0, .001, 1001), OTHER: read - .05 - .02 * t + rng.normal(0, .001, 1001)} for t in TRIPS]


second = lambda x: [{"agree": q["agree"], "read": q[READ], "swap": q[OTHER]} for q in x]
far = 0.0
for low, high in ((.5, .65), (.65, .5), (.6, .601)):
    one, two = [path(low, .33) for _ in SEEDS], [path(high, .31) for _ in SEEDS]
    mine = F.same(one, two, [READ, OTHER])
    for q, k in ((READ, "read"), (OTHER, "swap")):
        v, lo, hi, each = Z.R.three([Z.R.same_agreement(second(i), second(j), k) for i, j in zip(one, two)])
        far = max(far, *(abs(a - b) for a, b in zip((*mine[q][:3], *mine[q][3]), (v, lo, hi, *each))))
right("both programs bring the one that agrees less to the other's agreement, whichever it is", far < 1e-9, f"{far:.1e}")
trips = F.same([path(.5, .33, 0)] * 3, [path(.65, .31, 0)] * 3, [READ])["trips needed"][0]
right("the one that agrees more stays as it is", trips[1] == 0 and .4 < trips[0] < 1, str(trips))
lost = [[{**q, "agree": np.minimum(q["agree"], .55)} for q in path(.5, .33)] for _ in SEEDS]
right("out of reach is said by both", F.same(lost, [path(.8, .31) for _ in SEEDS], [READ]) is None and Z.R.same_agreement(second(lost[0]), second(path(.8, .31))) is None and F.halves(None)[0] == Z.Z.word(None, None) == "OUT OF REACH")

# --- the words, from both programs
same, seen = True, {}
for _ in range(30000):
    d = {}
    for q in ("1", "2a", "2b", "1, ADNI", "2a, ADNI", "2b, ADNI", "3", "4"):
        shift = rng.normal(.005, .015)
        for what in ("read", "swap"):
            c, half = rng.normal(rng.normal(shift, .008), rng.choice([.001, .008]), 3), abs(rng.normal(0, .008, 2))
            d[q, what] = [float(c.mean()), float(c.mean() - half[0]), float(c.mean() + half[1]), c.tolist()]
        if q != "3" and rng.random() < .03:
            d[q, "read"] = d[q, "swap"] = None
    c = rng.normal(-.01, .01)
    agree = [c, c - abs(rng.normal(0, .006)), c + abs(rng.normal(0, .006)), [c] * 3]
    asked = [q for q in ("1", "2a", "2b", "1, ADNI", "2a, ADNI", "2b, ADNI", "3")]
    w = {q: F.halves(d[q, "read"] and {READ: d[q, "read"], OTHER: d[q, "swap"]})[0] for q in asked} | {"3, agreement": F.F.keeps(agree), "4": "OUT OF REACH" if d["4", "read"] is None else F.V.more(d["4", "read"])}
    w |= F.follows(w)
    v = {q: Z.Z.word(d[q, "read"], d[q, "swap"]) for q in asked} | {"3, agreement": Z.Z.keeps(agree), "4": Z.reads(d["4", "read"])}
    v |= Z.last(v)
    same &= v == w
    for q, x in w.items():
        seen.setdefault(q, set()).add(x)
right("both programs say the same words, 30,000 made-up outcomes", same)
right("every word can be said", [len(seen[q]) for q in ("1", "4", "3, agreement", "what follows", "where it comes from", "the finished system")] == [4, 4, 3, 4, 5, 2], str({q: len(x) for q, x in seen.items()}))
told = (HERE / "RULES.md").read_text()
right("every word of the tables is in the rules", all(x.split(", IN FOUR")[0].rstrip(".") in told for q in ("what follows", "where it comes from", "the finished system") for x in seen[q] if x != "-"))
table = {("ADDS", "ADDS", "ADDS"): "IT IS THE REGIONS", ("ADDS", "NOTHING TO ADD", "ADDS"): "ANY OTHER 1 MM NETWORK ADDS AS MUCH", ("ADDS", "ADDS", "NOTHING TO ADD"): "SMALL MATCHES ADD AS MUCH AS REGIONS", ("ADDS", "ADDS", "CAN'T TELL"): "REGIONS OR ANOTHER NETWORK: CAN'T TELL",
         ("ADDS", "CAN'T TELL", "ADDS"): "REGIONS OR ANOTHER NETWORK: CAN'T TELL", ("NOTHING TO ADD", "ADDS", "ADDS"): "-"}
right("question 2's table, line by line", all(F.follows({"1": a, "1, ADNI": "CAN'T TELL", "2a": b, "2b": c, "3": "ADDS", "3, agreement": "CAN'T TELL"})["where it comes from"] == x for (a, b, c), x in table.items()))

# --- finished pieces of the second program
counted = []
Z.piece_of_a_test = lambda name, trips: counted.append(name) or {"agree": np.arange(3.0) * len(trips)}
one, two, three = Z.kept(here, "piece_of_a_test", "MP42", (0, .1)), Z.kept(here, "piece_of_a_test", "MP42", (0, .1)), Z.kept(here, "piece_of_a_test", "MP1", (0,))
right("a finished piece is opened, not made again, and belongs to its name", counted == ["MP42", "MP1"] and np.array_equal(one["agree"], two["agree"]) and three["agree"][1] == 1 and two["agree"][1] == 2 and not list(here.glob("*.part")))
# --- what is run, counted again, exported and read
word = {f"{k}{s}_{t}" for k in ("MP", "MM", "MC", "MW", "M", "N") for s in SEEDS for t in TRIPS}
right("the second program counts every piece that has a word", set(Z.FAR) == word and word | {f"MP{s}_fixed" for s in SEEDS} <= set(F.TODO) and set(Z.JOINS) <= set(F.HERE), f"{len(F.TODO)} pieces, {len(F.HERE)} joins on ADNI")
spec = importlib.util.spec_from_file_location("list504", HERE / "export/netlist.py")
L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L)
right("the export's networks are the ones that are scored", all(L.NET[f"{F.FRESH['M'][1]}{s}"]["run"] == F.NEW_RUN.format(s) and f"{L.NET[f'f{s}']['saved']}/{L.NET[f'f{s}']['run']}_step{L.NET[f'f{s}']['step']:05d}.npz" == F.OLD["M"].format(s) for s in SEEDS) and len(L.NET) == 3)
right("both programs open the same files", all((F.OLD[k].format(s), f"{F.FRESH[k][0]}/codes/{F.FRESH[k][1]}{s}.npz") == Z.files(k, s) for k in "MCWP" for s in SEEDS))
inputs = {x.split()[1] for x in (HERE / "inputs504.sha256").read_text().splitlines()}
need = {"stage384/ids.npy", "stage425/people.npz", F.BLURRED, "stage492/local/people.npz", "stage499/strength.json", "stage499/answer.json", *(f"stage418u/local/{x}" for x in ("people.npz", "own.npz", "wmh.npy"))}
need |= {f for k in "MNCWP" for s in SEEDS for f in Z.files(k, s) if not f.startswith("stage504/")} | {f"runs/{(Z.ONE_MM.format('aimalign493_', s) if k == 'M' else Z.TWO_MM.format(s))}/model_20000.pt" for k in "MN" for s in SEEDS}
need |= {f"stage499/local/pieces/{n}.npz" for n in F.BEFORE} | {f"stage492/local/trips/NP42_{t}.npz" for t in TRIPS}
need |= {f for s in SEEDS for f in (f"stage493/net/score/s{s}/local/set_said1.npz", *(f"stage493/net/score/s{s}/local/trips/{x}_0.npz" for x in ("said1", "plain1")), *(f"stage460/parts/{x}{s}.npz" for x in "cn"), f"stage492/local/set_N{s}.npz", f"stage492b/local/set_N{s}.npz", f"stage492/local/trips/N{s}_0.npz")}
need |= {"stage276/extra_keep.npy", *(f"{b}/{x}_ids.npy" for b in L.ALSO for x in ("train", "val", "test")), *(f"{x}/train_ids.npy" for x in L.FRESH.values()), *(f"runs/{F.NEW_RUN.format(s)}/report.json" for s in SEEDS)}   # the export's lists
right("every file that is read, but for the scans, has its checksum in the list, and no other", need == inputs, str(need ^ inputs)[:400])

# --- the numbers known before, as the rules give them
load = lambda f: json.loads((HERE.parent / f).read_text())
a, b, c, e, z = load("stage492/back/a/answer.json"), load("stage492/back/b/answer.json"), load("stage499/back/answer.json"), load("stage493/back/net_42_1_2/answer.json"), load("stage460/back/result.json")
near = lambda x: f"{x:.3f}".lstrip("0")
mean = lambda v, k, q: float(np.mean([v[f"{k}{s}|0"][q] for s in SEEDS]))
new = lambda k, q: float(np.mean([e["values"][f"{s}|{k}|0"][q] for s in SEEDS]))
rows = {"M": (new("said1", "agree"), new("said1", "read"), "not known"), "N": (mean(a["values"], "N", "agree"), mean(a["values"], "N", "read"), c["levels"]["N"]), "N+N'": (mean(a["values"], "NN", "agree"), mean(a["values"], "NN", "read"), c["levels"]["NN"]),
        "P": (mean(a["values"], "P", "agree"), mean(a["values"], "P", "read"), c["levels"]["P"]), "N+P": (mean(a["values"], "NP", "agree"), mean(a["values"], "NP", "read"), c["levels"]["NP"]), "C": (new("plain1", "agree"), new("plain1", "read"), z["readings"]["1 mm, contrastive, one match (276); both kinds"][0]),
        "W": (mean(a["values"], "W", "agree"), mean(a["values"], "W", "read"), z["readings"]["1 mm, contrastive, small T1-FLAIR matches (421); both kinds"][0])}
there = lambda x: x if isinstance(x, str) else f"not known, {near(x)}" if isinstance(x, float) else f"{near(x['agree'][0])}, {near(x[READ][0])}"
wrong = [k for k, (x, y, v) in rows.items() if f"| {k} | {near(x)}, {near(y)} | {there(v)} |" not in told]
right("the table of known numbers", not wrong, str([(k, near(rows[k][0]), near(rows[k][1]), there(rows[k][2])) for k in wrong]))
p = lambda d: f"{d[0]:+.3f} [{d[1]:.3f}, {d[2]:.3f}]".replace("+0.", "+.").replace("0.", ".")
g = load("stage499/back/gate.json")["same agreement"]
quoted = {"ADNI": p(a["same agreement"]["2b"]["read"]), "ADNI, other reader": p(g), "four": p(c["same agreement"]["NN"][READ]), "four, other reader": p(c["same agreement"]["NN"][OTHER]), "W": p(a["same agreement"]["W in place of P"]["read"]), "M against N": p(e["main"]["2"]),
          "finished": f"{near(c['levels']['F']['agree'][0])}, {near(c['levels']['F'][READ][0])}", "trips": f"{c['trips']}".lstrip("0")}
wrong = {k: v for k, v in quoted.items() if v not in told}
right("the differences quoted", not wrong, str(wrong))
print(f"{sum(ok)} of {len(ok)}" + (" ALL PASS" if all(ok) else " SOMETHING IS WRONG"))
