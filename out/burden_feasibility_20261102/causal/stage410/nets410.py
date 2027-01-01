"""Stage 410's rehearsal networks: random weights in the real runs' files. Run inside the made-up checkout, stage 353's warm.py first on PYTHONPATH.
  python nets410.py     adni/runs/ (contrastive, autoencoder; seeds 42, 1, 2) and stage 353's three checkpoints"""
import json
from pathlib import Path

import torch
import warm

D = Path("out/burden_feasibility_20261102")
ARGS = json.loads((Path(__file__).resolve().parent / "run_args.json").read_text())
FOLDERS = {"aeenc": "runs/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s{}", "aerecon": "runs/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aerecon_scanonly_s{}",
           "tuned": "stage353/ckpt/adni_n4_96_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s{}_step40000"}
for k, (kind, folder) in enumerate(FOLDERS.items()):
    for seed in (42, 1, 2):
        out = D / "adni" / folder.format(seed)
        out.mkdir(parents=True, exist_ok=True)
        a = {**ARGS, "seed": str(seed), "out": str(out), "recon_only": str(kind != "aeenc")}
        torch.manual_seed(seed)
        model = warm.T.build_encoder(warm.run_args())
        pool = warm.ae_arm(model, seed, 2, 96, 512)
        warm.cut_residual_channel(model)
        g = torch.Generator().manual_seed(1000 * k + seed)
        with torch.no_grad():
            for v in model.parameters():  # "training": the start plus noise of a third of its size
                v += torch.randn(v.shape, generator=g) * (v.std() if v.numel() > 1 else 0) / 3
        step = 40000 if kind == "tuned" else 20000
        torch.save({"model": model.state_dict(), "pool": pool.state_dict(), "step": step}, out / "model.pt")
        torch.save({"model": model.state_dict(), "pool": pool.state_dict(), "step": step}, out / f"model_{step:05d}.pt") if kind != "tuned" else None
        (out / "report.json").write_text(json.dumps({"args": a, "history": []}))
print("NETWORKS MADE")
