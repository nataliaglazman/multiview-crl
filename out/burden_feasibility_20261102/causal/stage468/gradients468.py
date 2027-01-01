"""Made-up numbers only: which loss reaches which part of S.   (PYTHONPATH: this folder, the study's folder, the shim, the repository)"""
import torch
from types import SimpleNamespace as N

import local468
import warm

torch.manual_seed(0)
nets = [warm.FlatEncoder(1, 32, 512) for _ in range(2)]
model = N(encoder=nets[0], encoder_v1=nets[1])
style, dec = local468.Style(model, 32), torch.nn.ModuleList(warm.ReconDecoder(544, 32) for _ in range(2))
x = torch.randn(64, 1, 32, 32, 32)
parts = {"content layer T1": nets[0].net[-1], "content layer FLAIR": nets[1].net[-1], "early layers T1": nets[0].net[0], "early layers FLAIR": nets[1].net[0], "style layer T1": style.heads[0], "style layer FLAIR": style.heads[1], "decoder T1": dec[0], "decoder FLAIR": dec[1]}
for name in ("own", "swap", "cs", "ss"):
    style.on = True
    pair = torch.stack([nets[v](x[v * 32 : (v + 1) * 32]).flatten(1) for v in range(2)])
    style.on = False
    kept = style()
    own, swap = style.rebuilt(dec, pair, kept, x, warm.recon_loss)
    terms = {"own": own, "swap": swap, **style.apart(pair, kept, 1)}
    for m in parts.values():
        m.zero_grad()
    terms[name].backward()
    print(name, {k: any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in m.parameters()) for k, m in parts.items()})
