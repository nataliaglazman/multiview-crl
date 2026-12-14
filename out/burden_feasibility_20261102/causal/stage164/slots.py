"""Stage 156, part D (rules in HANDOFF section 6, added 8 Dec about 10:40, before this code ran): crop training with
shared slots, on crop features (no images).

One block of slots per step A piece, as wide as given; each crop outputs the blocks of the pieces whose signature
contains it, in the same layout in both views. One MLP per crop and view (64 -> 128 -> 128 -> the crop's slots, SiLU).
For each pair of crops (r, s) in the arm, an InfoNCE between r's view-1 output and s's view-2 output on the blocks both
output (and r's view-2 against s's view-1 when r != s); the logit is minus the squared Euclidean distance (temperature
1). SAME uses the same-region pairs only, ALL every pair. Adam 1e-3, batches of 256, 4,000 steps.
"""

import numpy as np

ARMS = ("SAME", "ALL")
HIDDEN = 128
STEPS = 4000
BATCH = 256
LR = 1e-3
TEMPERATURE = 1.0


def layout(pieces, crops, widths):
    """{crop: [(piece index, slice into the crop's output)]} and each crop's width. widths: one per piece."""
    out, width = {}, {}
    for c in crops:
        start, blocks = 0, []
        for i, p in enumerate(pieces):
            if c in p["signature"]:
                blocks.append((i, slice(start, start + widths[i])))
                start += widths[i]
        out[c], width[c] = blocks, start
    return out, width


def pairs(crops, arm):
    if arm == "SAME":
        return [(c, c) for c in crops]
    return [(r, s) for i, r in enumerate(crops) for s in crops[i:]]


def shared_index(lay, r, s):
    """The columns of r's and of s's output that hold the blocks both crops output, in piece order."""
    mine = dict(lay[r])
    theirs = dict(lay[s])
    common = [i for i, _ in lay[r] if i in theirs]
    ir = np.concatenate([np.arange(mine[i].start, mine[i].stop) for i in common]) if common else np.zeros(0, int)
    is_ = np.concatenate([np.arange(theirs[i].start, theirs[i].stop) for i in common]) if common else np.zeros(0, int)
    return ir, is_


def train(feats, pieces, crops, widths, views, arm, seed, steps=STEPS, batch=BATCH, return_untrained=False):
    """Trained encoders on feats ({f"{crop}_{view}": (n, k)}), returned as an embed(feats) function. With
    return_untrained, also the embedding function at initialization (same seed)."""
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    lay, width = layout(pieces, crops, widths)
    keys = [f"{c}_{v}" for c in crops if width[c] for v in views]
    stats = {k: (feats[k].mean(0), feats[k].std(0) + 1e-8) for k in keys}
    nets = torch.nn.ModuleDict({
        k: torch.nn.Sequential(torch.nn.Linear(feats[k].shape[1], HIDDEN), torch.nn.SiLU(),
                               torch.nn.Linear(HIDDEN, HIDDEN), torch.nn.SiLU(),
                               torch.nn.Linear(HIDDEN, width[k.rsplit("_", 1)[0]]))
        for k in keys})

    def embedder(state):
        def embed(f):
            nets.load_state_dict(state)
            with torch.no_grad():
                return {k: nets[k](torch.as_tensor((f[k] - stats[k][0]) / stats[k][1], dtype=torch.float32)).numpy()
                        for k in keys}
        return embed

    untrained = embedder({k: v.clone() for k, v in nets.state_dict().items()})
    data = {k: torch.as_tensor((feats[k] - stats[k][0]) / stats[k][1], dtype=torch.float32) for k in keys}
    n = len(next(iter(data.values())))
    terms = []
    v1, v2 = views
    for r, s in pairs([c for c in crops if width[c]], arm):
        ir, is_ = shared_index(lay, r, s)
        if not len(ir):
            continue
        terms.append((f"{r}_{v1}", f"{s}_{v2}", ir, is_))
        if r != s:
            terms.append((f"{r}_{v2}", f"{s}_{v1}", ir, is_))
    opt = torch.optim.Adam(nets.parameters(), lr=LR)
    losses = []
    for step in range(steps):
        rows = torch.as_tensor(rng.choice(n, size=min(batch, n), replace=False))
        out = {k: nets[k](data[k][rows]) for k in keys}
        loss = 0.0
        for a, b, ia, ib in terms:
            x, y = out[a][:, ia], out[b][:, ib]
            logits = -torch.cdist(x, y) ** 2 / TEMPERATURE
            target = torch.arange(len(x))
            loss = loss + 0.5 * (torch.nn.functional.cross_entropy(logits, target)
                                 + torch.nn.functional.cross_entropy(logits.T, target))
        loss = loss / len(terms)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == steps - 1:
            losses.append((step, float(loss)))
    trained = embedder({k: v.clone() for k, v in nets.state_dict().items()})
    info = {"terms": len(terms), "loss": losses, "widths": {c: width[c] for c in crops}}
    return (trained, untrained, lay, info) if return_untrained else (trained, lay, info)


def blocks_of(emb, lay, crop, view, which):
    """The columns of one crop's output holding the given pieces' blocks (in piece order)."""
    cols = [np.arange(sl.start, sl.stop) for i, sl in lay[crop] if i in which]
    return emb[f"{crop}_{view}"][:, np.concatenate(cols)] if cols else None


def first_canonical(x, y):
    """The first canonical correlation between two blocks (each standardized and whitened)."""
    def white(a):
        a = a - a.mean(0)
        u, s, _ = np.linalg.svd(a, full_matrices=False)
        return u[:, s > 1e-9 * s.max()]
    return float(np.linalg.svd(white(x).T @ white(y), compute_uv=False)[0])


def score(emb, lay, pieces, above, targets, z, cols_of, views, kernel_r2):
    """Per piece: each crop copy's recovery (kernel R2 of the lattice targets, mean over targets) and purity, per view;
    the median; the first canonical correlation between crops' copies; and, for a local piece (one crop), the gain in
    the piece's own columns from the crop's shared blocks plus the local block over the shared blocks alone."""
    out = []
    for i, p in enumerate(pieces):
        row = {"factors": p["factors"], "signature": p["signature"], "copies": {}, "agreement": {}}
        allowed = [j for f in p["factors"] + above[i] for j in cols_of[f]]
        for c in p["signature"]:
            for v in views:
                b = blocks_of(emb, lay, c, v, [i])
                t = targets[i]
                rec = float(np.mean([kernel_r2(b, t[:, j]) for j in range(t.shape[1])]))
                own = float(np.mean([kernel_r2(z[:, allowed], b[:, k]) for k in range(b.shape[1])]))
                full = float(np.mean([kernel_r2(z, b[:, k]) for k in range(b.shape[1])]))
                row["copies"][f"{c}_{v}"] = {"recovery": rec, "own": own, "full": full,
                                            "purity": own / full if full >= 0.10 else None}
        row["recovery"] = float(np.median([x["recovery"] for x in row["copies"].values()]))
        sig = p["signature"]
        for v in views:
            for a in range(len(sig)):
                for b_ in range(a + 1, len(sig)):
                    row["agreement"][f"{sig[a]}-{sig[b_]}_{v}"] = first_canonical(
                        blocks_of(emb, lay, sig[a], v, [i]), blocks_of(emb, lay, sig[b_], v, [i]))
        if len(sig) == 1:
            c = sig[0]
            shared = [j for j, _ in lay[c] if j != i]
            own_cols = [j for f in p["factors"] for j in cols_of[f]]
            row["gain"] = {}
            for v in views:
                with_local = blocks_of(emb, lay, c, v, shared + [i])
                base = blocks_of(emb, lay, c, v, shared)
                gains = []
                for j in own_cols:
                    full_r2 = kernel_r2(with_local, z[:, j])
                    base_r2 = kernel_r2(base, z[:, j]) if base is not None else 0.0
                    gains.append(full_r2 - base_r2)
                row["gain"][v] = float(np.mean(gains))
            row["gain"]["mean"] = float(np.mean([row["gain"][v] for v in views]))
        out.append(row)
    return out


def verdict_d1(deltas):
    """deltas: per seed, ALL's mean shared recovery minus SAME's."""
    med = float(np.median(deltas))
    if med >= 0.05 and sum(d > 0 for d in deltas) >= 4:
        return med, "the cross-region losses improve the shared blocks"
    if med <= 0.01:
        return med, "they do not"
    return med, "unresolved"


def verdict_d2(gains):
    """gains: {local piece: [per seed gain]} in ALL."""
    if all(sum(g >= 0.10 for g in gs) >= 4 for gs in gains.values()):
        return "the local slots add information beyond the shared ones"
    if any(sum(g < 0.05 for g in gs) >= 3 for gs in gains.values()):
        return "they do not"
    return "unresolved"
