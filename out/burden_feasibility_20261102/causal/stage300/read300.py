"""Stage 300's reads (rules: causal/stage300/NOTES.md, written 21 Dec 18:49 before any code or result).
- Each block, trained and untrained, with stage 293's per-block reader (read293.block, unchanged: stage 145's
  core271.kernel_r2_multi on each view's 8 units, stage 151's targets, the 1,000 test subjects).
- E's regional code per seed: the 16 blocks side by side in parcel order g00-g15 (g09 and g10 are stage 293's bundles),
  and its untrained floor the same way, read with stage 286's reader (read286.one, unchanged).
- Gate G: stage 293's swapped code for seed 166, re-read, against stage 293's stored values.
Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
    python read300.py OUT.json [--seeds 166 ...] [--jobs 6]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path.insert(0, str(D / "causal" / "stage293"))
import read293 as R93  # noqa: E402  (puts stage 271's core271 and stage 286's read286 on the path)

K, R6 = R93.K, R93.R6
PARCELS = [f"g{i:02d}" for i in range(16)]
OLD = ("g09", "g10")
NEW = [p for p in PARCELS if p not in OLD]
SEEDS = (166, 167, 168, 169, 170)
P = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos"
B300 = HERE / "bundles"
B293 = D / "causal" / "stage293" / "bundles"
CODES = HERE / "codes"
ZC = D / "causal" / "stage275" / "inputs" / "codes_s166.npz"  # the rows stage 286 and stage 293 read R and the swap on
SWAP = D / "causal" / "stage293" / "codes" / "swap_s166.npz"
SWAP_READ = D / "causal" / "stage293" / "run" / "reads.json"
TOL = 1e-9


def run_name(parcel, seed):
    if parcel == "g09":
        return f"{P}_g09_nb1999_codebatch_predict0_c8_20k_s{seed}"
    return f"{P}_{parcel}_codebatch_predict0_c8_20k_s{seed}"


def bundle_path(parcel, seed, untrained=False):
    return (B293 if parcel in OLD else B300) / f"{run_name(parcel, seed)}{'.floor' if untrained else ''}.npz"


def test_rows():
    zc = np.load(ZC, allow_pickle=True)["test_zc"]
    bank = np.load(D / "bank_causal_nofield_fixedpos" / "test_zc.npy")[: len(zc)].astype(np.float32)
    if not np.array_equal(zc, bank):
        raise SystemExit(f"{ZC}'s rows are not the main bank's test rows")
    return zc


def regional(seed, zc, untrained=False, out_dir=CODES):
    """(path, sources): the seed's 16 blocks side by side, T1 then FLAIR, as stage 286's chart files."""
    code = np.zeros((2, len(zc), 8 * len(PARCELS)), np.float32)
    sources = {}
    for i, parcel in enumerate(PARCELS):
        path = bundle_path(parcel, seed, untrained)
        e = np.load(path, allow_pickle=True)
        meta = json.loads(str(e["meta"]))
        if bool(meta.get("untrained")) != untrained or Path(meta["source_run"]).name != run_name(parcel, seed):
            raise SystemExit(f"{path}: meta says untrained {meta.get('untrained')}, run {meta.get('source_run')}")
        if not np.allclose(e["z_content"], zc[:, K.COLUMNS], atol=1e-5):  # gate X
            raise SystemExit(f"{path}: rows differ from the main bank's test rows")
        if e["emb_view1"].shape != (len(zc), 8) or e["emb_view2"].shape != (len(zc), 8):
            raise SystemExit(f"{path}: not 8 units a view")
        code[0][:, 8 * i : 8 * (i + 1)], code[1][:, 8 * i : 8 * (i + 1)] = e["emb_view1"], e["emb_view2"]
        sources[parcel] = str(path)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{'fer' if untrained else 'er'}_s{seed}.npz"
    np.savez(path, code_test=code, zc_test=zc,
             meta=json.dumps({"blocks": {p: [8 * i, 8 * (i + 1)] for i, p in enumerate(PARCELS)}, "sources": sources,
                              "untrained": untrained, "units": int(code.shape[2])}))
    return path


def gate_g():
    """Largest difference between a re-read of stage 293's swapped code (seed 166) and its stored read."""
    _, row = R6.one("swap_s166", str(SWAP), [str(R93.REF)])
    old = json.loads(SWAP_READ.read_text())["swap"]["swap_s166"]
    gaps = [abs(row[v][k][i] - old[v][k][i]) for v in K.VIEWS for k in ("linear", "kernel") for i in (0, 1)]
    gaps += [abs(row[v]["own_r2"][f] - old[v]["own_r2"][f]) for v in K.VIEWS for f in old[v]["own_r2"]]
    same = row["complete_kernel"] == old["complete_kernel"] and row["complete_linear"] == old["complete_linear"]
    return {"largest_gap": float(max(gaps)), "verdicts_same": bool(same),
            "passes": bool(max(gaps) <= TOL and same)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()
    g = gate_g()
    print(f"gate G: largest gap {g['largest_gap']:.2e}, verdicts the same {g['verdicts_same']}", flush=True)
    if not g["passes"]:
        a.out.write_text(json.dumps({"gate_g": g}, indent=1))
        raise SystemExit("gate G fails: nothing is read")
    zc = test_rows()
    labels = {}
    for s in a.seeds:
        for parcel in NEW:
            labels[f"{parcel}_s{s}"] = bundle_path(parcel, s)
            labels[f"f{parcel}_s{s}"] = bundle_path(parcel, s, untrained=True)
    rows = Parallel(n_jobs=a.jobs)(delayed(R93.block)(label, str(path)) for label, path in labels.items())
    codes = {}
    for s in a.seeds:
        codes[f"er_s{s}"] = regional(s, zc, out_dir=CODES)
        codes[f"fer_s{s}"] = regional(s, zc, untrained=True, out_dir=CODES)
    read = Parallel(n_jobs=a.jobs)(delayed(R6.one)(label, str(path), [str(R93.REF)]) for label, path in codes.items())
    read = dict(read)
    report = {"gate_g": g, "seeds": a.seeds, "blocks": dict(rows),
              "er": {k: v for k, v in read.items() if k.startswith("er_")},
              "fer": {k: v for k, v in read.items() if k.startswith("fer_")}}
    for label in sorted(report["er"]):
        row = report["er"][label]
        print(f"{label}: kernel last {row['T1']['kernel'][0]:+.2f}/{row['FLAIR']['kernel'][0]:+.2f} "
              f"{'complete' if row['complete_kernel'] else 'not complete'}", flush=True)
    a.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
