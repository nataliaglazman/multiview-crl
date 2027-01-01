"""Stages 463 and 464, on the login node, standard Python only, reads only: do E1's and E2's conditions hold for the real files, and have E3's saved codes and the scans the right keys and sizes? Counts and yes or no, never a name.
usage: cat netlist.py check463.py | python3 - ADNI [fields]     fields: only the report settings that E1 compares, as JSON (for the test)"""
import hashlib
import io
import json
import os
import pickle
import struct
import sys
import zipfile

A = sys.argv[1]
KEYS = ("bank", "extra_bank", "seed", "steps", "recon_only", "small_matches")


def head(f):
    assert f.read(6) == b"\x93NUMPY"
    n = struct.unpack("<H" if f.read(2)[0] == 1 else "<I", f.read(2))[0]  # version 1 files; version 2 would show as an error below
    return eval(f.read(n).decode(), {"__builtins__": {}})


def array(f):
    h = head(f)
    raw, kind = f.read(), h["descr"]
    if kind.startswith("<U"):
        w = 4 * int(kind[2:])
        return h["shape"], [raw[i : i + w].decode("utf-32-le").rstrip("\0") for i in range(0, len(raw), w)] if w else []
    if kind == "<i8":
        return h["shape"], list(struct.unpack(f"<{len(raw) // 8}q", raw))
    raise SystemExit(f"another kind of array: {kind}")


class Named(dict):
    """Stands for OrderedDict, whose saved state needs a place for attributes."""


class Shapes(pickle.Unpickler):
    """A checkpoint's step and the sizes of its weights; no weight is loaded."""

    def persistent_load(self, _):
        return None

    def find_class(self, module, name):
        if name == "_rebuild_tensor_v2":
            return lambda storage, offset, size, *_: tuple(size)
        if (module, name) == ("collections", "OrderedDict"):
            return Named
        return type(name, (), {"__init__": lambda self, *a, **k: None, "__setstate__": lambda self, s: None})


def saved(path):
    with zipfile.ZipFile(path) as z:
        (name,) = [x for x in z.namelist() if x.endswith("/data.pkl")]
        return Shapes(io.BytesIO(z.read(name))).load()


def should(edge):
    out, last, k = {}, 1, 0
    for wide in (16, 32, 64, 64, 64)[: {96: 4, 192: 5}[edge]]:
        out[f"{k}.weight"], out[f"{k}.bias"], last, k = (wide, last, 4, 4, 4), (wide,), wide, k + 2
    return out | {f"{k + 1}.weight": (512, 13824), f"{k + 1}.bias": (512,)}


fields, bad = {}, []
BANKS = sorted({*ALSO, *(w["bank"] for w in NET.values())})
ids = {b: {s: array(open(f"{A}/{b}/{s}_ids.npy", "rb"))[1] for s in ("train", "val", "test")} for b in BANKS}
for c, w in NET.items():
    edge, bank, run, step, runs, export, recon, small = (w[x] for x in ("edge", "bank", "run", "step", "runs", "saved", "recon", "small"))
    a = json.load(open(f"{A}/{runs}/{run}/report.json"))["args"]
    a["bank"] = "/adni/" + ("/" + a["bank"].rstrip("/")).split("/adni/")[-1]
    fields[c] = {k: a[k] for k in KEYS if k in a}
    said = a.get("small_matches")
    ok = {"E1 trained on": a["bank"] == "/adni/" + bank and str(a.get("extra_bank", "None")) == "None", "E1 seed and length": str(a["seed"]) == w["seed"] and int(a["steps"]) == step, "E1 kind": (str(a["recon_only"]) == "True") == recon,
          "E1 small matches": said in (None, "None") if small is None else str(said).startswith(small)}
    if len(sys.argv) < 3:
        s = saved(f"{A}/{runs}/{run}/model_{step:05d}.pt")
        ok["E1 step"] = s["step"] == step
        for p in ("encoder.net.", "encoder_v1.net."):
            ok["E1 size of the network"] = ok.get("E1 size of the network", True) and {k[len(p):]: v for k, v in s["model"].items() if k.startswith(p)} == should(edge)
        with zipfile.ZipFile(f"{A}/{export}/{run}_step{step:05d}.npz") as z:
            sizes = {k: head(z.open(f"code_{k}.npy"))["shape"] for k in ("train", "val", "test")}
            ok["E3 sizes"] = sizes == {k: (2, len(v), 512) for k, v in ids[bank].items()}
            ok["E3 people, same order"] = array(z.open("ids_test.npy"))[1] == ids[bank]["test"]
    bad += [f"{c}: {k}" for k, v in ok.items() if not v]
    last = ok
if len(sys.argv) > 2:
    print(json.dumps(fields, indent=0))
    raise SystemExit
print(f"{len(NET)} networks, for each: {list(last)}")
files = {e: f"{A}/{d}/train_ids.npy" for e, d in FRESH.items()}
raw = {e: open(f, "rb").read() for e, f in files.items()}
who = array(io.BytesIO(raw[192]))[1]
keep = array(open(f"{A}/stage276/extra_keep.npy", "rb"))[1]
rows = [r for r in keep if who[r].split("/")[0] in STUDIES]
names = {who[r].split("/")[1][4 if who[r].split("/")[1].startswith("sub-") else 0:] for r in rows}
with zipfile.ZipFile(f"{A}/stage425/people.npz") as z:
    read, sha = array(z.open("rows.npy"))[1], array(z.open("who_file.npy"))[1][0]
E2 = {"nobody twice": len(set(rows)) == len(rows) == len({"/".join(who[r].split("/")[:2]) for r in rows}), "nobody in ADNI's set": not names & {x for b in ids.values() for v in b.values() for x in v}, "same list at 1 and 2 mm": raw[96] == raw[192],
      "the list stage 425 read": sha == hashlib.sha256(raw[192]).hexdigest(), "stage 425's people are all among them": set(read) <= set(rows)}
size = lambda d, s, v: head(open(f"{A}/{d}/{s}_{v}.npy", "rb"))["shape"]
E4 = {f"new people's scans' size at {e}": all(size(d, "train", v) == (len(who),) + (e,) * 3 for v in VIEWS) for e, d in FRESH.items()}
E4 |= {f"test scans' size, {w['bank']}": all(size(w["bank"], "test", v) == (len(ids[w["bank"]]["test"]),) + (w["edge"],) * 3 for v in VIEWS) for w in NET.values()}
bad += [k for k, v in (E2 | E4).items() if not v]
print(f"{len(rows)} people ({', '.join(str(sum(who[r].split('/')[0] == s for r in rows)) for s in STUDIES)}), {len(read)} with volumes; ADNI people of all sets {len({x for b in ids.values() for v in b.values() for x in v})}")
print({k: "yes" if v else "NO" for k, v in (E2 | E4).items()})
print("NOT AS THE CHECKS ASK:", bad or "nothing")
