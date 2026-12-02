"""Stage 95: saved chart codes (chart_check.py --save) as tabular-benchmark bundles. No training.

A chart bundle is its parent run's bundle (causal_bundle.py: the bank's 1,000 test subjects with their true factors,
own parts and SCM) with emb_view1 / emb_view2 replaced by the chart's test codes (T1, FLAIR). The chart file's factor
rows must equal the parent bundle's, so that both describe the same subjects in the same order; otherwise it stops.

    python out/burden_feasibility_20261102/causal/stage95/chart_bundles.py OUT_DIR NAME=CHART_NPZ=PARENT_BUNDLE ...
    python out/burden_feasibility_20261102/causal/stage95/chart_bundles.py --compare A.npz B.npz
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

COLUMNS = [0, 1, 2, 5, 6, 7, 8]  # bank.CAUSAL_FACTORS' keys: the columns of a chart file's zc_test the bundle keeps


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def chart_bundle(chart_path, parent_path, out_path):
    chart = np.load(chart_path, allow_pickle=True)
    parent = np.load(parent_path, allow_pickle=True)
    z = parent["z_content"]
    zc = chart["zc_test"][:, COLUMNS]
    if zc.shape != z.shape or not np.allclose(zc, z, atol=1e-5):
        raise ValueError(f"{chart_path} and {parent_path} do not describe the same test subjects")
    codes = chart["code_test"]
    if codes.ndim != 3 or codes.shape[0] != 2 or codes.shape[1] != len(z):
        raise ValueError(f"{chart_path}: code_test has shape {codes.shape}, expected (2, {len(z)}, units)")
    meta = json.loads(str(parent["meta"]))
    units = codes.shape[2]
    meta.update(
        source_run=f"stage 95 chart ({units} units) of {json.loads(str(chart['meta']))['parent']}",
        features=f"chart{units}",
        chart_file=str(chart_path),
        chart_sha256=sha256(chart_path),
    )
    kept = {k: parent[k] for k in parent.files if k not in ("emb_view1", "emb_view2", "meta")}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        **kept,
        emb_view1=np.asarray(codes[0], dtype=np.float32),
        emb_view2=np.asarray(codes[1], dtype=np.float32),
        meta=json.dumps(meta, indent=2),
    )
    return units


def compare(a_path, b_path):
    """Largest absolute difference per array the two bundles share (meta excluded)."""
    a, b = np.load(a_path, allow_pickle=True), np.load(b_path, allow_pickle=True)
    out = {}
    for k in sorted(set(a.files) & set(b.files) - {"meta"}):
        out[k] = float(np.max(np.abs(a[k].astype(np.float64) - b[k].astype(np.float64)))) if a[k].shape == b[k].shape \
            else f"shapes {a[k].shape} and {b[k].shape}"
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out_dir", type=Path, nargs="?")
    p.add_argument("triples", nargs="*", help="NAME=CHART_NPZ=PARENT_BUNDLE")
    p.add_argument("--compare", nargs=2, type=Path)
    a = p.parse_args()
    if a.compare:
        print(json.dumps(compare(*a.compare)))
        return
    for triple in a.triples:
        name, chart, parent = triple.split("=")
        units = chart_bundle(chart, parent, a.out_dir / f"{name}.npz")
        print(f"BUNDLE {a.out_dir / (name + '.npz')} from {chart} ({units} units) and {parent}")


if __name__ == "__main__":
    main()
