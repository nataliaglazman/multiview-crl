"""Stage 450, the GPU job without training (rules: causal/stage450/RULES.md, question 3b): codes of changed scans for H, T and AE, seeds 42, 1, 2.   python style450.py --adni A --out O [--limit SECONDS]
The two changes, their random numbers and the reading order are stage 420's (style420.py, imported). Gate G4: every unchanged code is the saved one within .001 of a number's spread.
Files with one row a person stay in O/style on the cluster; the report and the log hold group results only."""
import argparse
import json
from pathlib import Path

import export384 as Q
import numpy as np
import style420 as S

SEEDS = (42, 1, 2)
KINDS = {"H": ("stage450/runs/adni_n4_96_s450_head128_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s{}", 20000, "stage450/exports/H_s{}.npz"),
         "T": ("stage404/runs/adni_n4_96_s404_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s{}", 20000, "stage404/exports/final_s{}_20000.npz"),
         "AE": ("runs/adni_n4_96_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s{}", 40000, "stage353/exports/final_s{}_40000.npz")}


def main():
    import torch
    import warm

    p = argparse.ArgumentParser()
    p.add_argument("--adni", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=float, default=900)
    a = p.parse_args()
    job, device = Q.Job(a), "cuda" if torch.cuda.is_available() else "cpu"
    job.report = {"stage": 450}
    ids = [np.load(job.adni / f"bank_n4_96/{s}_ids.npy", allow_pickle=True).astype(str) for s in S.SPLITS]
    everyone, sizes = np.concatenate(ids), [len(x) for x in ids]
    if not np.array_equal(np.load(job.adni / "stage384/ids.npy").astype(str), everyone):
        job.stop("G3: other people than stage 384's, or another order")
    nets = {}
    for k, (run, step, _) in KINDS.items():
        for i, s in enumerate(SEEDS):
            state = torch.load(job.adni / run.format(s) / f"model_{step:05d}.pt", map_location="cpu", mmap=True)
            if state["step"] != step:
                job.stop(f"G4: the checkpoint of {k}{i} is of step {state['step']}")
            nets[f"{k}{i}"] = []
            for part in ("encoder.", "encoder_v1."):
                net = warm.FlatEncoder(1, S.EDGE, S.UNITS)
                net.load_state_dict({x.removeprefix(part): v for x, v in state["model"].items() if x.startswith(part)})
                nets[f"{k}{i}"].append(net.to(device).eval())
    job.note(f"{len(nets)} networks loaded on {device}")
    n = len(everyone)
    code = {k: {c: np.empty((2, n, S.UNITS), np.float32) for c in ("clean", "moved", "curve")} for k in nets}
    truth = {"moved": np.empty((2, n, 6)), "curve": np.random.default_rng([420, 9]).uniform(-S.POWER, S.POWER, (2, n))}
    for v, view in enumerate(S.VIEWS):
        rng, twin = (np.random.default_rng([420, v]) for _ in range(2))
        for j, (split, size) in enumerate(zip(S.SPLITS, sizes)):
            bank = np.load(job.adni / f"bank_n4_96/{split}_{view}.npy", mmap_mode="r")
            if bank.shape != (size,) + (S.EDGE,) * 3:
                job.stop("the scans have another shape")
            for i in range(0, size, S.BATCH):
                x = torch.from_numpy(np.array(bank[i : i + S.BATCH])).to(device).float()[:, None]
                here = slice(sum(sizes[:j]) + i, sum(sizes[:j]) + i + len(x))
                truth["moved"][v, here] = np.hstack([twin.uniform(-S.TURN, S.TURN, (len(x), 3)), twin.uniform(-S.SHIFT, S.SHIFT, (len(x), 3))])
                scans = {"clean": x, "moved": warm.jitter(x, S.SHIFT, S.TURN, rng), "curve": S.curve(x, np.exp(truth["curve"][v, here]))}
                with torch.no_grad():
                    for k, pair in nets.items():
                        for c, y in scans.items():
                            code[k][c][v, here] = pair[v].net(y).cpu().numpy()
                job.on_time()
        if rng.random() != twin.random():
            job.stop("the moves written down are not the moves made")
        job.note(f"{view} done")
    far = {}
    for k, x in code.items():
        with np.load(job.adni / KINDS[k[:-1]][2].format(SEEDS[int(k[-1])])) as d:
            saved = np.concatenate([d[f"code_{q}"] for q in S.SPLITS], axis=1)
        far[k] = float((np.abs(x["clean"] - saved) / np.maximum(saved.std(1, keepdims=True), 1e-12)).max())
        if not all(np.isfinite(y).all() for y in x.values()) or not far[k] <= S.CODE_TOL:
            job.stop(f"G4: {k} is not finite, or gives its saved code only within {far[k]:.1e} of a number's spread")
    (job.out / "style").mkdir(exist_ok=True)
    Q.put(job.out / "style/truth.npz", **truth)
    for k, x in code.items():
        Q.put(job.out / f"style/{k}.npz", **x)
    job.report |= {"G4 largest gap to the saved codes": far, "people": n, "seconds": round(job.spent())}
    (job.out / "style_report.json").write_text(json.dumps(job.report, indent=1))
    job.note(f"gate G4 passes: codes within {max(far.values()):.1e}")
    print("STYLE COMPLETE", flush=True)


if __name__ == "__main__":
    main()
