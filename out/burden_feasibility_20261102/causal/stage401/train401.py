"""Stage 401. Train all three methods on the same simulated scans, with no labels."""

import argparse
import copy
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from brains401 import SEEDS, SIDE, SPLITS, load_bank, planted_scans
from detail401 import DetailLoss, standardize, training_targets

HERE = Path(__file__).resolve().parent
WIDTH, BATCH, STEPS = 12, 32, 1500
ARMS = ("ae", "plain", "detail")
CELLS = SIDE // 8
FLAT = 16 * CELLS**3


def encoder():
    layers = []
    for a, b in [(1, 4), (4, 8), (8, 16)]:
        layers += [nn.Conv3d(a, b, 4, stride=2, padding=1), nn.GELU()]
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(FLAT, WIDTH))


def decoder():
    return nn.Sequential(
        nn.Linear(WIDTH, FLAT),
        nn.GELU(),
        nn.Unflatten(1, (16, CELLS, CELLS, CELLS)),
        nn.ConvTranspose3d(16, 8, 4, stride=2, padding=1),
        nn.GELU(),
        nn.ConvTranspose3d(8, 4, 4, stride=2, padding=1),
        nn.GELU(),
        nn.ConvTranspose3d(4, 1, 4, stride=2, padding=1),
    )


def pair(net):
    return nn.ModuleList([net, copy.deepcopy(net)])


def global_match(codes):
    a, b = [F.normalize(standardize(z), dim=1) for z in codes]
    scores = a @ b.T / 0.1
    return -scores.log_softmax(0).diag().mean() - scores.log_softmax(1).diag().mean()


def batches(seed, n, steps):
    rng = np.random.default_rng(seed)
    return torch.from_numpy(np.stack([rng.choice(n, BATCH, replace=False) for _ in range(steps)]))


def digest(net, rows):
    h = hashlib.sha256(rows.cpu().numpy().tobytes())
    for p in net.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def train(arm, start, train_scans, schedule, seed):
    device = train_scans.device
    nets = copy.deepcopy(start).to(device)
    model = nn.ModuleList([nets])
    if arm == "ae":
        decoders = pair(decoder()).to(device)
        model.append(decoders)
    elif arm == "detail":
        detail = DetailLoss(WIDTH, training_targets(train_scans)).to(device)
        places = detail.sample(len(schedule), torch.Generator(device=device).manual_seed(seed + 20000))
        model.append(detail)
    elif arm != "plain":
        raise ValueError(arm)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, fused=device.type == "cuda")
    losses = []
    for step, rows in enumerate(schedule.unbind()):
        x = train_scans[:, rows]
        optimizer.zero_grad(set_to_none=True)
        z = [net(scan) for net, scan in zip(nets, x.unbind())]
        if arm == "ae":
            main = sum(F.mse_loss(dec(code), scan) for dec, code, scan in zip(decoders, z, x.unbind())) / 2
        else:
            main = global_match(z)
        local = detail(z, rows, places[step]) if arm == "detail" else main.new_zeros(())
        loss = main + 4 * local
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        losses.append(torch.stack((loss.detach(), main.detach(), local.detach())))
    return nets, torch.stack(losses).cpu().numpy()


@torch.no_grad()
def export(nets, scans):
    return np.stack(
        [torch.cat([net(x).cpu() for x in scan.split(128)]).numpy() for net, scan in zip(nets.eval(), scans.unbind())]
    )


def run(seed, bank, anatomy, device, out):
    torch.manual_seed(seed)
    start = pair(encoder()).to(device)
    scans, labels, sizes = planted_scans(bank, seed)
    n = SPLITS["train"]
    schedule = batches(seed, n, STEPS).to(device)
    data = dict(seed=seed, sizes=sizes, y=np.column_stack([labels, anatomy]), start=export(start, scans))
    for arm in ARMS:
        now = time.monotonic()
        data["hash_" + arm] = digest(start, schedule)
        nets, losses = train(arm, start, scans[:, :n], schedule, seed)
        data[arm] = export(nets, scans)
        data["loss_" + arm] = losses
        if not np.isfinite(losses).all() or not np.isfinite(data[arm]).all():
            raise ValueError("nonfinite training result")
        print(seed, arm, f"{time.monotonic() - now:.1f}s", flush=True)
    if len({data["hash_" + arm] for arm in ARMS}) != 1:
        raise RuntimeError("unmatched starts or batches")
    with out.open("xb") as f:
        np.savez_compressed(f, **data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out", type=Path, default=HERE / "runs")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.backends.cudnn.allow_tf32 = False
    print(torch.__version__, device, "threads", torch.get_num_threads(), flush=True)
    bank, anatomy = load_bank()
    bank = bank.to(device)
    for seed in SEEDS:
        path = args.out / f"{seed}.npz"
        if path.exists():
            raise FileExistsError(path)
        run(seed, bank, anatomy, device, path)


if __name__ == "__main__":
    main()
