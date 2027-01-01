"""Stage 370's tests of the patch term. From the repo root, PYTHONPATH as run370.sh."""
import copy
import math

import numpy as np
import torch

import places370 as P
import training.losses as losses
import warm370 as W

BANK = "out/burden_feasibility_20261102/bank_causal_nofield_fixedpos_s370_cube"
dev = "cuda" if torch.cuda.is_available() else "cpu"


def centre(maps):
    m = maps[:, 0].clamp_min(0)
    size, total = m.shape[-1], m.sum((1, 2, 3))
    axis = (torch.arange(size, device=m.device) + .5) * 64 / size
    return torch.stack([(m.sum(d) * axis).sum(1) / total for d in ((2, 3), (1, 3), (1, 2))], 1)


def marker():
    """A soft ball off the centre, moved by the trainer's own jitter, put back at the scan's and at the 8-voxel map's resolution. Voxels."""
    rng = np.random.default_rng(0)
    axes = torch.stack(torch.meshgrid(*[torch.arange(64.) + .5] * 3, indexing="ij"))
    for shift, turn, name in ((2, 3, "the training's moves"), (10, 0, "shifts to 10"), (0, 25, "turns to 25 degrees"), (8, 20, "both, large")):
        at = torch.as_tensor(rng.uniform(22, 42, (64, 3)), dtype=torch.float32)
        x = torch.exp(-((axes[None] - at[:, :, None, None, None]) ** 2).sum(1) / (2 * 5. ** 2))[:, None].to(dev)
        moved = W.jitter(x, shift, turn, rng)
        theta = W.jitter.theta
        wrong = theta.clone()
        a = torch.linalg.inv(theta[:, :, :3])
        wrong[:, :, :3], wrong[:, :, 3:] = a, -a @ theta[:, :, 3:]  # undoing the inverse: the move made twice
        err = lambda v, ref: (centre(v) - ref).norm(dim=1)
        fine, coarse = centre(x), centre(torch.nn.functional.avg_pool3d(x, 8))
        low = torch.nn.functional.avg_pool3d(moved, 8)
        got = dict(moved=err(moved, fine), undone=err(P.undo(moved, theta), fine), wrong=err(P.undo(moved, wrong), fine), map_moved=err(low, coarse), map_undone=err(P.undo(low, theta), coarse), map_wrong=err(P.undo(low, wrong), coarse))
        print(f"marker, {name}: mean (largest) error in voxels " + ", ".join(f"{k} {v.mean():.2f} ({v.max():.2f})" for k, v in got.items()))
        assert got["undone"].max() < .5 and got["map_undone"].max() < 4 and got["map_undone"].mean() < .5 * got["map_moved"].mean() and got["wrong"].mean() > 1.5 * got["moved"].mean() and got["map_wrong"].mean() > 1.5 * got["map_moved"].mean()


def loss():
    """The place-wise loss equals the trainer's own InfoNCE place by place, and is at the guessing level for shuffled people."""
    g = torch.Generator().manual_seed(1)
    z = torch.randn(64, 32, 8, generator=g) + torch.randn(32, 32, 8, generator=g).repeat(2, 1, 1)
    std = lambda h: (h - h.mean(1, keepdim=True)) / (h.std(1, keepdim=True) + 1e-6)
    ref = torch.stack([losses.infonce_loss(std(torch.stack(z[:, :, p].chunk(2))), torch.nn.CosineSimilarity(dim=-1), torch.nn.CrossEntropyLoss(), tau=.1, estimated_content_indices=[list(range(32))], subsets=[(0, 1)], cross_view_negs_only=True).squeeze() for p in range(8)]).mean()
    assert torch.allclose(P.match(z, .1), ref, atol=1e-5), (P.match(z, .1), ref)
    same = torch.zeros(64, 32, 8)
    print(f"loss: equals the trainer's own at each place ({float(ref):.4f}); no information {float(P.match(same, .1)):.3f} = 2 ln 32 = {2 * math.log(32):.3f}")
    assert abs(float(P.match(same, .1)) - 2 * math.log(32)) < 1e-4


def network():
    """On real cut scans: which places are used; the loss for true and shuffled pairs; gradients from the patch term alone; the tapped map is the network's own; stage 302's code is unmoved."""
    args = W.run_args()
    torch.manual_seed(6)
    model = W.T.build_encoder(args)
    W.ae_arm(model, 6, 2, 64, 8)
    W.cut_residual_channel(model)
    model.to(dev).train()
    tap, heads = P.Tap(model), P.Heads().to(dev)
    clean = W.Bank(BANK, "train", "t1_04").images(np.arange(32), dev)
    x = W.jitter(clean, 2, 3, np.random.default_rng(3))
    theta = W.jitter.theta
    model._encode(x, 2, None)
    maps = tap.take()
    want = torch.cat([model.encoder.net[:6](x[:32]), model.encoder_v1.net[:6](x[32:])])
    assert torch.equal(maps, want) and maps.shape == (64, 64, 8, 8, 8)
    keep = P.places(clean, theta)
    print("places used:", int(keep.sum()), "of 512:", keep.nonzero().tolist())
    tissue = torch.nn.functional.avg_pool3d((clean[:, :1] != 0).float(), 8).mean(0)[0]
    assert bool((tissue[keep] >= .49).all()) and keep[4, 4, 4] and keep[4, 4, 5] and keep[4, 5, 4] and 6 <= int(keep.sum()) <= 8  # the three that hold the spot; partly empty ones vary by batch
    far = theta.clone()
    far[0, 0, 3] = 1.9  # one scan moved almost out of view: nothing is left
    assert int(P.places(clean, far).sum()) == 0
    value, _ = P.term(maps, theta, clean, heads, args.tau)
    value.backward()
    early = [float(net.net[0].weight.grad.norm()) for net in (model.encoder, model.encoder_v1)]
    late = [net.net[6].weight.grad for net in (model.encoder, model.encoder_v1)]
    print(f"patch term alone: loss {float(value):.3f}; gradient norm at the first convolution T1 {early[0]:.4f}, FLAIR {early[1]:.4f}; at the last convolution {late}")
    assert min(early) > 0 and late == [None, None]
    # a short fit of the heads and early layers: true pairs fall below guessing, shuffled pairs do not
    bank, ends = W.Bank(BANK, "train", "t1_04"), {}
    for name in ("true pairs", "shuffled pairs"):
        m, h = copy.deepcopy(model), copy.deepcopy(heads)
        for net in (m.encoder.net, m.encoder_v1.net):
            net[P.LAYER]._forward_hooks.clear()
        t, rng = P.Tap(m), np.random.default_rng(5)
        opt, seen = torch.optim.AdamW([*m.parameters(), *h.parameters()], lr=1e-3), []
        for _ in range(150):
            c = bank.images(rng.choice(2000, 32, replace=False), dev)
            if name[0] == "s":
                c = torch.cat([c[:32], c[32:][torch.as_tensor(rng.permutation(32), device=dev)]])
            m._encode(W.jitter(c, 2, 3, rng), 2, None)
            v, _ = P.term(t.take(), W.jitter.theta, c, h, args.tau)
            opt.zero_grad(set_to_none=True)
            v.backward()
            opt.step()
            seen.append(float(v))
        print(f"{name}: loss at the start {np.mean(seen[:10]):.2f}, after 150 steps {np.mean(seen[-20:]):.2f} (guessing {2 * math.log(32):.2f})")
        ends[name[0]] = np.mean(seen[-20:])
    assert ends["t"] < ends["s"] - .3 and ends["s"] > 6.8


for f in (marker, loss, network):
    f()
print("TESTS PASS")
