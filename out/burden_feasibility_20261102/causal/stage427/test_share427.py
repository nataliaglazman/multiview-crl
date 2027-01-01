"""Stage 427, after gate S ran out of memory on the first real start: the gradient at the code is the same number with and without the networks' graph. Made-up scans.   python test_share427.py"""
from types import SimpleNamespace

import numpy as np
import torch

import local415 as L
import local421
import test_nets427 as N
import warm

at = np.arange(64) // 16
boxes = (at[:, None, None] * 16 + at[None, :, None] * 4 + at[None, None, :]).astype(np.int16)
nets = N.network()
torch.manual_seed(0)
x = [torch.randn(12, 1, 64, 64, 64) for _ in range(2)]
args = warm.run_args()
args.content_channels, args.contrastive_loss_type = 512, "infonce"
small = L.SmallMatches(512, 64, L.shares(boxes, local421.EDGE))
small.watch(nets)
size = lambda y, code: torch.autograd.grad(y, code, retain_graph=True)[0].float().square().mean().sqrt()
got = []
for graph in (True, False):
    small.on = True
    with torch.set_grad_enabled(graph):
        code = torch.cat([n(v).flatten(1) for n, v in zip(nets, x)])
    small.on = False
    if not graph:
        code.requires_grad_()
    main = warm.T.contrastive_loss(code, SimpleNamespace(project=lambda h: h), args, torch.nn.CosineSimilarity(dim=-1), torch.nn.CrossEntropyLoss(), None)
    term = small(torch.stack(code.chunk(2)))
    got.append([float(v) for v in (main, term, size(main, code), size(4 * term, code))])
print(got)
assert got[0] == got[1]
print("SAME WITH AND WITHOUT THE GRAPH")
