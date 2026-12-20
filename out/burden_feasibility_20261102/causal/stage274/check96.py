"""Check the 96-cubed encoder against independent head formulas, using random input only."""

import copy, types, torch, warm
from torch.nn import functional as F

assert warm.__file__.endswith("/stage274/warm.py")
torch.set_num_threads(4)
torch.manual_seed(1337)
x = torch.randn(2, 1, 96, 96, 96)
for seed in [42, 1, 2]:
    reference = None
    for arm, expected in [("flat", 7078400), ("grid3", 885248), ("shared", 295936)]:
        torch.manual_seed(seed)
        obj = types.SimpleNamespace(encoder=warm.FlatEncoder(2, 96, 512, arm))
        warm.cut_residual_channel(obj)
        enc = obj.encoder
        trunk, head = enc.net[:8], enc.net[8:]
        assert sum(p.numel() for p in trunk.parameters()) == 427184
        assert sum(p.numel() for p in head.parameters()) == expected
        if reference is None:
            reference = copy.deepcopy(trunk.state_dict())
        assert all(torch.equal(reference[k], v) for k, v in trunk.state_dict().items())
        assert all(torch.equal(v, obj.encoder_v1.state_dict()[k]) for k, v in enc.state_dict().items())
        z = enc(x)
        assert z.shape == (2, 512, 1, 1, 1) and torch.isfinite(z).all()
        with torch.no_grad():
            h = trunk(x)
            assert tuple(h.shape) == (2, 64, 6, 6, 6)
            if arm == "flat":
                manual = F.linear(h.flatten(1), head[1].weight, head[1].bias)
            elif arm == "grid3":
                xs = h.reshape(2, 64, 3, 2, 3, 2, 3, 2).mean((3, 5, 7))
                manual = F.linear(xs.flatten(1), head[2].weight, head[2].bias)
            else:
                cells = h.flatten(2).transpose(1, 2)
                apply = lambda v, layer: F.linear(v, layer.weight.flatten(1), layer.bias)
                manual = apply(F.gelu(apply(cells, head[0])), head[2]).mean(1)
            torch.testing.assert_close(z.flatten(1), manual, rtol=1e-5, atol=2e-7)
        z.square().mean().backward()
        assert all(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in enc.parameters())
        print(arm, seed, expected, "max error", float((z.flatten(1) - manual).abs().max()), "gradient OK")
