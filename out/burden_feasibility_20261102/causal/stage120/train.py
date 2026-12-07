"""Stage 120 (rules in HANDOFF section 6, written 4 Dec before this ran): the stage 115b follow-up's 14-unit autoencoder
baseline at full resolution.

One network per view (T1, FLAIR) codes each 64^3 scan as stored in the bank, with no pooling, in 14 values and rebuilds
it. It keeps the follow-up's loss, optimizer, batch size, seed, splits and export format. It trains until the validation
loss stops falling: at most --max-epochs, stopping once --patience epochs bring no new low, and keeping the checkpoint
with the lowest validation loss. The untrained control is the same network at its starting weights.

Writes models.pt, trained.npz, untrained.npz and training.json; the follow-up's compare.py reads them unchanged, and
causal/stage115b_autoencoder_images/render.py draws the figure from them (it imports this file as `train`).

    python train.py BANK OUT [--seed 42] [--max-epochs 1000] [--patience 50] [--device cuda]
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

UNITS = 14
EDGE = 64
SPLITS = ("train", "val", "test")
VIEWS = ("t1", "flair")


class Autoencoder(nn.Module):
    """64^3 -> 14 values -> 64^3: four stride-2 convolutions down to 4^3, one linear map, and the mirror image."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(1, 16, 4, stride=2, padding=1), nn.GELU(),  # 32^3
            nn.Conv3d(16, 32, 4, stride=2, padding=1), nn.GELU(),  # 16^3
            nn.Conv3d(32, 64, 4, stride=2, padding=1), nn.GELU(),  # 8^3
            nn.Conv3d(64, 64, 4, stride=2, padding=1), nn.GELU(),  # 4^3
            nn.Flatten(), nn.Linear(64 * 4**3, UNITS),
        )
        self.decoder = nn.Sequential(
            nn.Linear(UNITS, 64 * 4**3), nn.GELU(), nn.Unflatten(1, (64, 4, 4, 4)),
            nn.ConvTranspose3d(64, 64, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose3d(64, 32, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose3d(32, 16, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose3d(16, 1, 4, stride=2, padding=1),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def images(path):
    """A split's scans as stored, (subject, 1, 64, 64, 64) float32: the follow-up's images() without its pooling."""
    volumes = np.load(path, mmap_mode="r")
    if volumes.ndim != 4 or volumes.shape[1:] != (EDGE,) * 3:
        raise ValueError(f"{path}: expected (subject, {EDGE}, {EDGE}, {EDGE})")
    if not len(volumes):
        return torch.zeros((0, 1) + (EDGE,) * 3)
    return torch.cat([torch.tensor(np.asarray(volumes[i:i + 32], dtype=np.float32)).unsqueeze(1)
                      for i in range(0, len(volumes), 32)])


def loss(model, x):
    # The follow-up's loss: averaged within subject so larger foregrounds do not receive larger weights.
    weight = (x != 0).to(x.dtype) + 0.1
    return (((model(x) - x).square() * weight).flatten(1).sum(1) / weight.flatten(1).sum(1)).mean()


def validation(model, volumes, device):
    model.eval()
    with torch.no_grad():
        return sum(len(x) * loss(model, x.to(device)).item() for x in volumes.split(32)) / len(volumes)


def encode(net, volumes, device):
    with torch.no_grad():
        parts = [net.encoder(x.to(device)).cpu().numpy() for x in volumes.split(32)]
    return np.concatenate(parts) if parts else np.zeros((0, UNITS), dtype=np.float32)


def fit(data, seed, max_epochs, patience, device):
    torch.manual_seed(seed)
    model = Autoencoder().to(device)
    twin = copy.deepcopy(model).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    train = data["train"].to(device)
    order = torch.Generator().manual_seed(seed)
    best, best_epoch, weights, curve, stopped = float("inf"), 0, None, [], "cap"
    for epoch in range(1, max_epochs + 1):
        model.train()
        for index in torch.randperm(len(train), generator=order).split(32):
            optimizer.zero_grad(set_to_none=True)
            loss(model, train[index.to(train.device)]).backward()
            optimizer.step()
        val = validation(model, data["val"], device)
        curve.append(round(val, 6))
        if val < best:
            best, best_epoch, weights = val, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            stopped = "patience"
            break
    if weights is None:
        raise ValueError("No finite validation loss")
    model.load_state_dict(weights)
    model.eval()
    codes = [{split: encode(net, volumes, device) for split, volumes in data.items()} for net in (model, twin)]
    metrics = {"epoch": best_epoch, "validation_loss": best, "epochs_run": len(curve), "stopped": stopped,
               "curve": curve}
    return codes, metrics, weights


def train(bank, out, seed, max_epochs, patience, device):
    ids = {f"ids_{split}": np.load(bank / f"{split}_ids.npy", allow_pickle=True).astype(str) for split in SPLITS}
    exports = [{f"code_{split}": [] for split in SPLITS} for _ in range(2)]
    metrics, weights = {}, {}
    for view in VIEWS:
        data = {split: images(bank / f"{split}_{view}.npy") for split in SPLITS}
        for split, volumes in data.items():
            if len(volumes) != len(ids[f"ids_{split}"]):
                raise ValueError(f"{view}/{split}: images and subject IDs differ in number")
        codes, metrics[view], weights[view] = fit(data, seed, max_epochs, patience, device)
        for export, view_codes in zip(exports, codes):
            for split, values in view_codes.items():
                export[f"code_{split}"].append(values)
        print(view, {k: v for k, v in metrics[view].items() if k != "curve"}, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(weights, out / "models.pt")
    for name, export in zip(("trained", "untrained"), exports):
        np.savez_compressed(out / f"{name}.npz", **ids, **{k: np.stack(v) for k, v in export.items()})
    (out / "training.json").write_text(json.dumps(
        {"seed": seed, "units": UNITS, "edge": EDGE, "max_epochs": max_epochs, "patience": patience, "views": metrics},
        indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bank", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.max_epochs < 1 or args.patience < 1:
        parser.error("--max-epochs and --patience must be positive")
    train(args.bank, args.out, args.seed, args.max_epochs, args.patience, args.device)


if __name__ == "__main__":
    main()
