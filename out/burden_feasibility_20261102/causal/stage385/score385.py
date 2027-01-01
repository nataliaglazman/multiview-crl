"""Stage 385's scorer (rules in NOTES.md, written first). From the repository root:
    python score385.py encode PEOPLE OUT [test]   codes of a bank's test split and the rebuilding errors ("test": gate G2 on the main bank, old runs only)
    python score385.py score OUT PROCS [test]     reads, bias, gates and the word -> OUT/RESULT.txt, OUT/result.json ("test": the old autoencoders stand in for AE-shift)"""
import json, sys, time, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
T = Path(__file__).resolve().parent; D = T.parents[1]; MAIN = "out/burden_feasibility_20261102/bank_causal_nofield_fixedpos"
sys.path[:0] = [str(D), str(D / "causal/stage123"), str(D / "causal/stage184"), str(D / "causal/stage306/pc/width")]
C = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c10_20k_a100_s{}"; A = "ssl_ae_recon_restail_t104_causal_nofield_fixedpos_c10_20k_a100_s{}"
N = "ssl_ae_recon_jit2rot3_restail_t104_causal_nofield_fixedpos_c10_20k_a100_s{}"
ARMS = {"contrastive": (C, range(66, 76)), "old autoencoder": (A, range(66, 76)), "AE-shift": (N, range(66, 71))}; PAIRED = range(66, 71)
SCANS, HOW, BURDEN, KEPT = ("T1", "FLAIR"), ("T1", "FLAIR", "both"), 2, .40


def encode(people, out, test):
    import torch, ae_bank as AB, causal_bundle as CB, code_audit, warm
    dev = warm.pick_device(); out.mkdir(parents=True, exist_ok=True); bank = warm.Bank(people, "test", "t1_04", 1000, True); val = warm.Bank(MAIN, "val", "t1_04", residual=True); err = {}
    for b in (bank, val): b.t1, b.flair, b.residuals = np.array(b.t1), np.array(b.flair), tuple(np.array(r) for r in b.residuals)  # in memory: the disk is slow and shared
    print("scans loaded", flush=True)
    for arm, (stem, seeds) in ARMS.items():
        if test and arm == "AE-shift": continue
        for s in seeds:
            run = D / "runs" / stem.format(s); rep, model, pool, residual, step = code_audit.load_run(run, dev); assert residual and step == 20000 and rep["args"]["seed"] == str(s) and rep["args"]["content_units"] == "10", run
            codes = warm.features(model, bank, dev, pool=pool)["code"]; f = out / f"{arm.replace(' ', '_')}_s{s}.npz"; CB.save(f, bank, people, "t1_04", codes, {"source_run": str(run), "step": step, "untrained": False, "features": "code"})
            if test:
                old = np.load(D / "causal" / (run.name + ".npz")); new = np.load(f); print(arm, s, "largest code difference", max(float(np.abs(old[k] - new[k]).max()) for k in ("emb_view1", "emb_view2")), "code SD", round(float(old["emb_view1"].std()), 2), "people equal", np.array_equal(old["z_own"], new["z_own"]), flush=True)
            if arm != "contrastive":
                dec = torch.nn.ModuleList([AB.Decoder(10) for _ in range(2)]); dec.load_state_dict(torch.load(run / "model.pt", map_location="cpu", weights_only=False)["decoders"]); dec = dec.to(dev)
                v = AB.validation(model, pool, dec, val, 10, dev); last = rep["history"][-1]["loss"]; assert max(abs(v[0] - last["t1"]), abs(v[1] - last["flair"])) < 2e-5, (run, v, last)
                err[f"{arm}|{s}"] = AB.validation(model, pool, dec, bank, 10, dev)
    for k, v in enumerate(("t1_04", "flair")): err[f"PC10|{SCANS[k]}"] = components(people, v, dev)
    (out / "errors.json").write_text(json.dumps(err)); print("ENCODED", out)


def components(people, v, dev, k=10):
    """Rebuilding error of k principal components fitted on the 2,000 training people, as stage 306's pca306_pc.py."""
    import torch
    tr = np.load(f"{MAIN}/train_{v}.npy", mmap_mode="r"); te = np.load(f"{people}/test_{v}.npy", mmap_mode="r"); n = len(tr); m = np.zeros(64**3)
    for i in range(0, n, 250): m += (np.asarray(tr[i:i + 250]).reshape(-1, 64**3) != 0).sum(0)
    keep = np.flatnonzero(m > 0); w = np.sqrt(m[keep] / n + .1).astype(np.float32); X = np.concatenate([np.asarray(tr[i:i + 250]).reshape(-1, 64**3)[:, keep].astype(np.float32) for i in range(0, n, 250)]); mu = X.mean(0); X -= mu; X *= w
    G = torch.zeros(n, n, dtype=torch.float64, device=dev)
    for j in range(0, X.shape[1], 20000): c = torch.from_numpy(X[:, j:j + 20000]).to(dev).double(); G += c @ c.T
    ev, U = torch.linalg.eigh(G); ev = ev.flip(0)[:k].cpu().numpy(); U = U.flip(1)[:, :k].cpu().numpy(); V = X.T @ (U / np.sqrt(ev)).astype(np.float32); off = np.ones(64**3, bool); off[keep] = False; out = []
    for i in range(0, len(te), 200):
        Y = np.asarray(te[i:i + 200]).reshape(-1, 64**3).astype(np.float32); wt = (Y != 0) + .1; Z = Y[:, keep]; e = Z - mu - (((Z - mu) * w) @ V @ V.T) / w; out += ((((e**2) * wt[:, keep]).sum(1) + ((Y[:, off]**2) * wt[:, off]).sum(1)) / wt.sum(1)).tolist()
    return float(np.mean(out))


def views(f):
    d = np.load(f, allow_pickle=False); a, b = (np.asarray(d[k], float) for k in ("emb_view1", "emb_view2")); return {"T1": a, "FLAIR": b, "both": np.column_stack((a, b))}, np.asarray(d["z_content"], float), np.asarray(d["z_own"], float), np.asarray(d["causal_adj"], float)


def read(key, f):
    """Held-out predictions of the seven own parts from each scan's code: {scan: {reader: (1000, 7)}}."""
    import seed_stability as SS
    v, _, own, _ = views(f); folds = SS.fold_list(len(own)); return key, {s: SS.cross_fit(v[s], [own], folds)[0] for s in SCANS}


def bias(key, f, how):
    import width304b as B
    v, z, own, adj = views(f); B.learner("fixed"); return key, how, B.errors(z, adj, own, v[how], range(100, 300), [np.arange(len(z))])


def r2(y, p): return 1 - ((y - p)**2).sum(0) / ((y - y.mean(0))**2).sum(0)


def score(out, procs, test):
    from joblib import Parallel, delayed
    t = time.time(); files = {(arm, s): out / f"{('old autoencoder' if test and arm == 'AE-shift' else arm).replace(' ', '_')}_s{s}.npz" for arm, (_, ss) in ARMS.items() for s in ss}
    ref = views(files["contrastive", 66]); assert all(np.array_equal(views(f)[2], ref[2]) and np.array_equal(views(f)[1], ref[1]) and np.isfinite(views(f)[0]["both"]).all() for f in files.values()) and len(ref[1]) == 1000
    names = json.loads(str(np.load(files["contrastive", 66])["meta"]))["content_factor_names"]; assert names[BURDEN] == "burden"
    P = dict(Parallel(procs)(delayed(read)(k, f) for k, f in files.items())); R = {k: {s: {q: r2(P[k][s][0], P[k][s][1][q]) for q in ("linear", "kernel")} for s in SCANS} for k in P}
    G = {}
    for k, h, e in Parallel(procs)(delayed(bias)(k, f, h) for k, f in files.items() for h in HOW): G[k, h] = float(np.mean(e))
    B = lambda k, s, q="kernel": float(R[k][s][q][BURDEN]); kept = lambda arm: sum(min(B((arm, s), v) for v in SCANS) >= KEPT for s in ARMS[arm][1])
    L = ["Stage 385: the autoencoder with the contrastive model's shifts, and both models on 1,000 newly simulated people" + ("  *** TEST RUN: old autoencoders stand in for AE-shift ***" if test else ""), ""]
    stem = A if test else N; H = [json.loads((D / "runs" / stem.format(s) / "report.json").read_text())["history"] for s in PAIRED]; E = np.array([[[x["loss"]["t1"], x["loss"]["flair"]] for x in h] for h in H]) * 1e4; steps = [x["step"] for x in H[0]]; assert steps == list(range(0, 20001, 2000))
    trains = [x["loss"]["train"] for h in H for x in h[1:]]; g1 = kept("contrastive") >= 8; g2 = bool(np.isfinite(E).all() and np.isfinite(trains).all() and (E[:, -1] < E[:, 1]).all()); m = E.mean(0); fall = 100 * (1 - m[-1] / m[-3])
    L += [f"Gate, contrastive keeps burden on the new people: {kept('contrastive')} of 10 (needs 8): {'passes' if g1 else 'FAILS'}", f"Gate, AE-shift's loss is finite and falls: {'passes' if g2 else 'FAILS'}", ""]
    # the main difference
    n = 1000; sq = {}; rng = np.random.default_rng(385); point = {}
    for s in SCANS:
        for arm in ("contrastive", "AE-shift"):
            for q in PAIRED: yy, pp = P[arm, q][s][0][:, BURDEN], P[arm, q][s][1]["kernel"][:, BURDEN]; sq[arm, q, s] = (yy, (yy - pp)**2)
        point[s] = float(np.mean([B(("contrastive", q), s) - B(("AE-shift", q), s) for q in PAIRED]))
    draws = {s: np.empty(10000) for s in SCANS}
    for i in range(10000):
        r, q = rng.integers(0, n, n), rng.integers(66, 71, 5)
        for s in SCANS:
            yy = sq["contrastive", 66, s][0][r]; var = ((yy - yy.mean())**2).sum(); draws[s][i] = np.mean([(sq["AE-shift", k, s][1][r].sum() - sq["contrastive", k, s][1][r].sum()) / var for k in q])
    ci = {s: np.percentile(draws[s], [2.5, 97.5]).tolist() for s in SCANS}; k = kept("AE-shift")
    word = "no word: a gate fails" if not (g1 and g2) else "THE MISSING SHIFTS EXPLAINED THE MISS" if k >= 4 else "THE GAP HOLDS WITH SHIFTS" if k <= 1 and all(point[s] >= .20 and ci[s][0] > 0 for s in SCANS) else "NOT SETTLED"
    L += [f"AE-shift keeps burden in {k} of 5 runs; the old autoencoder in {kept('old autoencoder')} of 10", "Contrastive minus AE-shift, burden, kernel reader, seeds 66-70 paired: " + "; ".join(f"{s} {point[s]:+.3f} [{ci[s][0]:+.3f}, {ci[s][1]:+.3f}]" for s in SCANS),
          f"WORD: {word}", "This never shows that the loss alone is the reason: similar batches and the prediction loss still differ."]
    if (fall > 5).any(): L.append(f"Beside the word: AE-shift's validation error was still falling by over 5% in the last 4,000 steps (T1 {fall[0]:.1f}%, FLAIR {fall[1]:.1f}%).")
    L += ["", "Burden's own part on the new people, R2: mean over runs [lowest, highest]"]
    for arm, (_, ss) in ARMS.items(): L.append(f"  {arm:16s} " + " | ".join(f"{s} {q} {np.mean(a):+.3f} [{min(a):+.2f}, {max(a):+.2f}]" for s in SCANS for q in ("linear", "kernel") for a in [[B((arm, x), s, q) for x in ss]]))
    L += ["", "AE-shift, each run, kernel, T1 / FLAIR: " + "; ".join(f"s{s} {B(('AE-shift', s), 'T1'):+.3f} / {B(('AE-shift', s), 'FLAIR'):+.3f}" for s in PAIRED), "", "All seven own parts, kernel reader, mean over runs, T1 / FLAIR"]
    for arm, (_, ss) in ARMS.items(): L.append(f"  {arm:16s} " + "  ".join(f"{f} {np.mean([R[arm, x]['T1']['kernel'][i] for x in ss]):.2f}/{np.mean([R[arm, x]['FLAIR']['kernel'][i] for x in ss]):.2f}" for i, f in enumerate(names)))
    L += ["", "Bias left in the simulated causal test (true effect 1; 200 studies), mean over runs, T1 / FLAIR / both scans"]
    for arm, (_, ss) in ARMS.items(): L.append(f"  {arm:16s} " + " / ".join(f"{np.mean([G[(arm, x), h] for x in ss]):.3f}" for h in HOW) + "   (seeds 66-70: " + " / ".join(f"{np.mean([G[(arm, x), h] for x in PAIRED]):.3f}" for h in HOW) + ")")
    er = json.loads((out / "errors.json").read_text()); L += ["", "Rebuilding error on the new people, unmoved input, x1e-4, T1 / FLAIR"]
    for arm in ("old autoencoder", "AE-shift"): a = np.array([er[f"{'old autoencoder' if test else arm}|{s}"] for s in ARMS[arm][1]]) * 1e4; L.append(f"  {arm:16s} {a[:, 0].mean():.1f} / {a[:, 1].mean():.1f}   (seeds 66-70: {a[:5, 0].mean():.1f} / {a[:5, 1].mean():.1f})")
    L += [f"  10 components    {er['PC10|T1'] * 1e4:.1f} / {er['PC10|FLAIR'] * 1e4:.1f}", "", "AE-shift's validation error by step, mean of five runs, x1e-4, T1 / FLAIR: " + "; ".join(f"{a} {b[0]:.1f}/{b[1]:.1f}" for a, b in zip(steps, m)), f"  change over the last 4,000 steps: T1 {-fall[0]:+.1f}%, FLAIR {-fall[1]:+.1f}%"]
    (out / "RESULT.txt").write_text("\n".join(L) + "\n"); (out / "result.json").write_text(json.dumps({"word": word, "point": point, "ci": ci, "kept": {a: kept(a) for a in ARMS}, "r2": {f"{a}|{s}": {v: {q: r.tolist() for q, r in d.items()} for v, d in x.items()} for (a, s), x in R.items()}, "bias": {f"{a}|{s}|{h}": v for ((a, s), h), v in G.items()}, "errors": er, "names": names}))
    print("\n".join(L)); print(f"SCORED in {time.time() - t:.0f} s")


if __name__ == "__main__":
    test = sys.argv[-1] == "test"
    if sys.argv[1] == "encode": encode(sys.argv[2], Path(sys.argv[3]), test)
    else: score(Path(sys.argv[2]), int(sys.argv[3]), test)
