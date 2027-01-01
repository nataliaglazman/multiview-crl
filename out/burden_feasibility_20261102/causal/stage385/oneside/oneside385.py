"""Rules: RULES.md.   python oneside385.py draws OUT | read OUT KIND SEED | result OUT      (from the repository root)"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "out/burden_feasibility_20261102/causal/stage385/inside")
import inside385 as I  # noqa: E402

TARGETS = ("contrast", "brightness", "noise")


def draws(out):
    """The generator's own numbers for the 1,000 people, and gate R."""
    import torch

    sys.path.insert(0, str(I.ROOT / "causal/stage123"))   # as new_people.sh does
    import bank as B

    torch.set_num_threads(1)
    args, ds = B.run_args(.4, None, None, False, True), {}
    for split, n in (("train", 2000), ("test", 1000)):   # bank.chunk's own steps with render385.py's options
        d = ds[split] = B.T.make_dataset(args, split, n)
        if split == "test":
            d._inner.seed = 385042
        d._inner.scm = B.causal_scm(args.seed)
        B.set_field(d._inner.renderer, "off"); B.set_gain(d._inner.renderer, "on"); B.set_position(d._inner.renderer, "fixed")
        d[0]
    d = ds["test"]
    d._fixed_mean, d._fixed_scale = ds["train"]._fixed_mean, ds["train"]._fixed_scale
    zc, inner, z, tries = np.load(I.NEW / "test_zc.npy"), d._inner, np.zeros((1000, 2, 3)), []
    for i in range(1000):
        for attempt in range(inner.MAX_LESION_RESAMPLES + 1):
            q = inner._draw_pseudo_mri(inner._candidate_seed(i, attempt))
            if np.array_equal(np.asarray(q["z_content"], np.float32)[:9], zc[i]):
                break
        else:
            raise SystemExit(f"GATE R FAILS: a person's numbers do not come back ({i})")
        tries.append(attempt)
        z[i] = np.stack([q["z_style_v1"][:3].numpy(), q["z_style_v2"][:3].numpy()])
    same = []
    for i in (0, 1, 250, 777, 999):
        item = d[i]
        same += [bool(np.array_equal(item["image"][v][0].numpy().astype(np.float16), np.load(I.NEW / f"test_{k}.npy", mmap_mode="r")[i])) for v, k in enumerate(("t1_04", "flair"))]
    if not all(same):
        raise SystemExit(f"GATE R FAILS: scans drawn again are not the saved ones: {same}")
    y = np.stack([z[..., 0].clip(-1, 1), z[..., 1].clip(-1, 1), np.abs(z[..., 2])], -1)
    note = {"redrawn people": int(sum(t > 0 for t in tries)), "scans equal": same, "T1 with FLAIR, r": [round(float(np.corrcoef(y[:, 0, j], y[:, 1, j])[0, 1]), 3) for j in range(3)], "share cut": [round(float((np.abs(z[..., j]) >= 1).mean()), 3) for j in range(2)], "style size": float(inner.renderer.style_scale)}
    np.savez(out / "draws.npz", y=y, note=json.dumps(note))
    print("GATE R passes", note, flush=True)


def read(out, kind, seed):
    import causal_bundle
    import code_audit
    import torch
    import torch.nn.functional as F
    import warm

    done = out / f"{kind}_s{seed}.npz"
    if done.exists():
        return
    t0, run, n = time.time(), I.ROOT / "runs" / I.RUNS["contrastive" if kind == "untrained" else kind].format(seed), 1000
    rep, model, pool, residual, step = code_audit.load_run(run, "cpu", trained=kind != "untrained")
    assert residual and rep["args"]["seed"] == str(seed) and step == (0 if kind == "untrained" else 20000)
    if kind == "untrained":
        causal_bundle.calibrate(model, pool, warm.Bank(str(I.MAIN), "train", "t1_04", residual=True), "cpu", subjects=320)
    bank, side = warm.Bank(str(I.NEW), "test", "t1_04", n, True), np.load(out / "draws.npz")["y"]
    before = [np.load(I.ROOT / f"causal/stage385/inside/out/{kind}_s{seed}{e}.npz") for e in ("", "_last")]
    seven, mix, keep, gaps, again = before[0]["y"], np.random.default_rng(3850).permutation(n), {}, [], []
    for v, (enc, how) in enumerate(zip((model.encoder, model.encoder_v1), ("T1", "FLAIR"))):
        box, code, boxes, last = [], np.empty((n, 10), np.float32), np.empty((n, 64 * 256), np.float32), np.empty((n, 64 * 16**3), np.float32)
        hook = enc.layers[3].register_forward_hook(lambda m, i, o: box.append(F.avg_pool3d(o, (2, 2, 4)).flatten(1).numpy().copy()))
        with torch.no_grad():
            for i in range(0, n, 32):
                box.clear()
                at = slice(i, min(i + 32, n))
                h = enc(bank.images(np.arange(at.start, at.stop), "cpu").chunk(2)[v])
                code[at], boxes[at], last[at] = pool.head(pool.pooled_view(h, v))[:, :10].numpy(), box[0], h.flatten(1).numpy()
        hook.remove()
        if kind != "untrained":
            with np.load(I.CODES / f"{'contrastive' if kind == 'contrastive' else 'AE-shift'}_s{seed}.npz") as d:
                q = d[("emb_view1", "emb_view2")[v]]
                gaps.append(float(np.abs(code - q).max() / q.std()))
        y = side[:, v]
        y = (y - y.mean(0)) / y.std(0)
        feats = {"code": code, "boxes": boxes, "last": last}
        del boxes, last
        for l in ("code", "boxes", "last"):
            k, wide, _ = I.products(feats.pop(l), l != "code")
            p = I.predictions(k, wide, np.hstack([y, y[mix], seven]))
            old = before[l == "last"][f"{l}|{how}"]
            again.append(float(np.abs(((seven - p[:, 6:])**2).mean(0) - ((seven - old)**2).mean(0)).max()))
            keep[f"{l}|{how}"] = np.concatenate([[1 - ((t - p[:, j:j + 3])**2).mean(0) for j, t in ((0, y), (3, y[mix]))]])   # own, shuffled x 3 targets
    if gaps and not max(gaps) < 1e-2 or not max(again) < 1e-3:
        raise SystemExit(f"GATE C FAILS: {kind} {seed}: {gaps} {again}")
    np.savez(done.with_name(f".{done.name}"), **keep)
    done.with_name(f".{done.name}").rename(done)
    print(time.strftime("%T"), kind, seed, f"{time.time() - t0:.0f} s, code gap", max(gaps, default=0), "seven factors again within", max(again), flush=True)


def result(out):
    got = {(k, s): dict(np.load(out / f"{k}_s{s}.npz")) for k in I.KINDS for s in I.SEEDS}
    looks, part = ("T1", "FLAIR"), {}
    for (k, s), d in got.items():
        for l in I.LAYERS:
            part[k, s, l] = float(np.mean([d[f"{l}|{h}"][0, :2] for h in looks]))
    lines = ["ONE-SCAN PART: layer | " + " | ".join(I.KINDS)]
    for l in ("boxes", "last", "code"):
        lines.append(f"{l} | " + " | ".join(f"{np.mean([part[k, s, l] for s in I.SEEDS]):.3f} ({' '.join(f'{part[k, s, l]:.3f}' for s in I.SEEDS)})" for k in I.KINDS))
    lines += ["", "layer | look | target | " + " | ".join(I.KINDS)]
    for l in ("boxes", "last", "code"):
        for h in looks:
            for j, t in enumerate(TARGETS):
                lines.append(f"{l} | {h} | {t} | " + " | ".join(f"{np.mean([got[k, s][f'{l}|{h}'][0, j] for s in I.SEEDS]):.3f}" for k in I.KINDS))
    mixed = max(float(np.mean([got[k, s][f"{l}|{h}"][1, j] for s in I.SEEDS])) for k in I.KINDS for l in I.LAYERS for h in looks for j in range(3))
    a = [(part["contrastive", s, "boxes"] >= .60, part["contrastive", s, "boxes"] - part["contrastive", s, "code"] >= .30) for s in I.SEEDS]
    b = [part["autoencoder", s, "code"] - part["contrastive", s, "code"] for s in I.SEEDS]
    lines += ["", f"shuffled people, highest mean: {mixed:.3f} ({'passes' if mixed < .02 else 'FAILS'})",
              f"RULE a: inside >= .60 in {sum(x for x, _ in a)} of 5, code at least .30 less in {sum(x for _, x in a)} of 5: {'HOLDS' if all(x and z for x, z in a) else 'does not hold'}; inside minus code " + " ".join(f"{part['contrastive', s, 'boxes'] - part['contrastive', s, 'code']:+.3f}" for s in I.SEEDS),
              f"RULE b: autoencoder's code minus contrastive code >= .20 in {sum(x >= .2 for x in b)} of 5: {'HOLDS' if all(x >= .2 for x in b) else 'does not hold'}; " + " ".join(f"{x:+.3f}" for x in b)]
    (out / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    o = Path(sys.argv[2])
    draws(o) if sys.argv[1] == "draws" else read(o, sys.argv[3], int(sys.argv[4])) if sys.argv[1] == "read" else result(o)
