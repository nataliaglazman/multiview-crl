"""Check that the second pass is reproducible, independent and differentiable."""
import sys
from types import SimpleNamespace

import torch

import train470
import warm


def check():
    torch.manual_seed(42)
    net = SimpleNamespace(net=torch.nn.Sequential(
        torch.nn.Conv3d(1, 3, 4, 2, 1), torch.nn.GELU(),
        torch.nn.Conv3d(3, 4, 4, 2, 1), torch.nn.GELU(),
        torch.nn.Conv3d(4, 5, 4, 2, 1), torch.nn.GELU()))
    x = torch.randn(16, 1, 32, 32, 32)
    key = [42042, 1450, 1]
    got = train470.maps(net, x, key)
    baseline = torch.cat([net.net(warm.jitter(part, 3., 3., train470.np.random.default_rng([*key, i])))
                          for i, part in enumerate(x.split(8))])
    assert torch.equal(got, baseline)
    weights = tuple(net.net.parameters())
    g, b = [torch.autograd.grad(y.square().mean(), weights) for y in (got, baseline)]
    assert all(torch.equal(i,j) and torch.count_nonzero(i) for i,j in zip(g, b))
    with torch.no_grad():
        for other in ([42042,1451,1], [42042,1450,0], [42002,1450,1]):
            assert not torch.equal(got, train470.maps(net, x, other))
        assert torch.equal(got, train470.maps(net, x, key))
    print("Independent movements, restart replay and early gradients pass")


if __name__ == "__main__":
    sys.exit(check())
