"""Stage 302's bundle: stage 277's bundle277.py with this stage's linked spot as the bank's eighth factor.

    python causal/stage302/bundle302.py RUN OUT.npz [--untrained]        (bundle277.py's own arguments)

bundle277.py loads the run and hands the test subjects' code to causal_bundle.save. This stage's bank stores the
main bank's latents and graph unchanged (latent column 3 is the spot's own part), so two things in the saved bundle
have to be this stage's and are set here, before the bundle's identity is computed:

  - the spot's factor column is its VALUE, 0.6 * brain + 0.8 * column 3 (z_content);
  - the graph has the edge brain -> spot (causal_adj).

z_own is unchanged: the spot's own part is column 3's noise, which causal_bundle.own_noise returns for a column
without parents; that is checked. Run from the repo root with causal/stage267 first on PYTHONPATH (warm is stage
267's copy), then the stage root, the shim and the repo root.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage277")]
import spot302 as S2  # noqa: E402  (it puts stage 283, the stage root and the repo root on the path)

sys.path.insert(0, str(HERE.parent / "stage267"))  # so `warm` is stage 267's copy again, as bundle277.py checks


def save(out, test, root, t1key, embeddings, extra):
    """causal_bundle.save with the spot's value and the edge brain -> spot. Returns the row count."""
    import causal_bundle as C

    columns = list(C.B.CAUSAL_FACTORS)
    names = list(C.B.CAUSAL_FACTORS.values())
    if not (Path(root) / "bank302.json").exists():
        raise SystemExit(f"{root} is not a stage 302 bank")
    zc = np.asarray(test.zc, dtype=np.float64)
    j, parent = columns.index(S2.DIM), columns.index(S2.PARENT)
    if names[j] != "spot" or names[parent] != "brain":
        raise SystemExit(f"the factors are {names}: not this stage's eight")
    z = np.asarray(zc[:, columns], dtype=np.float32)
    z[:, j] = S2.value(zc)
    own = np.asarray(C.own_noise(zc, root, columns), dtype=np.float32)
    if abs(np.corrcoef(own[:, j], zc[:, S2.DIM])[0, 1]) < 0.999999:
        raise SystemExit("the spot's own part is not latent column 3")
    adj = np.load(f"{root}/causal_adj.npy")[np.ix_(columns, columns)].astype(np.float32)
    if adj[:, j].any() or adj[j].any():
        raise SystemExit("the stored graph already links the spot")
    adj[parent, j] = 1.0
    latents = {"z_content": z, "causal_adj": adj}
    edges = tuple(C.B.CAUSAL_EDGES) + ((S2.PARENT, S2.DIM),)
    settings = {"bank": root, "t1key": t1key, "causal_edges": edges, "test_subjects": len(z),
                "spot": {"link": S2.LINK, "own": S2.OWN, "radius": S2.RADIUS, "centre": list(S2.CENTRE)}}
    meta = {
        "content_factor_names": names,
        "views": ["1", "2"],
        "causal": True,
        "stage302": "the spot's column is its value (0.6 * brain + 0.8 * own part); causal_adj has brain -> spot; "
                    "z_own's spot column is the own part (latent column 3)",
        **extra,
        **C.identity_record(latents, settings, len(z), "match"),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        **latents,
        z_own=own,
        emb_view1=np.asarray(embeddings[0], dtype=np.float32),
        emb_view2=np.asarray(embeddings[1], dtype=np.float32),
        meta=json.dumps(meta, indent=2),
    )
    return len(z)


if __name__ == "__main__":
    S2.B.CAUSAL_FACTORS = dict(S2.FACTORS8)
    import bundle277  # noqa: E402  (stage 277)
    import causal_bundle  # noqa: E402

    if causal_bundle.B is not S2.B or list(causal_bundle.B.CAUSAL_FACTORS.values())[3] != "spot":
        raise SystemExit("causal_bundle does not see this stage's eight factors")
    causal_bundle.save = save
    bundle277.main()
