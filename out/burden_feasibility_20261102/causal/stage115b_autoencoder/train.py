"""Train separate 14-unit reconstruction baselines for T1 and FLAIR."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

UNITS = 14
SPLITS = ("train", "val", "test")


class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(1, 8, 4, stride=2, padding=1), nn.GELU(),
            nn.Conv3d(8, 16, 4, stride=2, padding=1), nn.GELU(),
            nn.Flatten(), nn.Linear(16 * 4**3, UNITS),
        )
        self.decoder = nn.Sequential(
            nn.Linear(UNITS, 16 * 4**3), nn.GELU(), nn.Unflatten(1, (16, 4, 4, 4)),
            nn.ConvTranspose3d(16, 8, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose3d(8, 1, 4, stride=2, padding=1),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def images(path):
    volumes = np.load(path, mmap_mode="r")
    if volumes.ndim != 4:
        raise ValueError(f"{path}: expected (subject, depth, height, width)")
    batches = [
        F.adaptive_avg_pool3d(torch.tensor(volumes[i:i + 32], dtype=torch.float32).unsqueeze(1), 16)
        for i in range(0, len(volumes), 32)
    ]
    return torch.cat(batches)


def loss(model, x):
    # Average within subject so larger foregrounds do not receive larger weights.
    weight = (x != 0).to(x.dtype) + 0.1
    return (((model(x) - x).square() * weight).flatten(1).sum(1) / weight.flatten(1).sum(1)).mean()


def fit(data, seed, epochs, device):
    torch.manual_seed(seed)
    model = Autoencoder().to(device)
    twin = copy.deepcopy(model).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batches = DataLoader(TensorDataset(data["train"]), batch_size=32, shuffle=True,
                         generator=torch.Generator().manual_seed(seed))
    best, best_epoch, weights = float("inf"), None, None
    for epoch in range(1, epochs + 1):
        model.train()
        for (x,) in batches:
            optimizer.zero_grad(set_to_none=True)
            loss(model, x.to(device)).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val = sum(len(x) * loss(model, x.to(device)).item() for x in data["val"].split(32)) / len(data["val"])
        if val < best:
            best, best_epoch, weights = val, epoch, copy.deepcopy(model.state_dict())
    if weights is None:
        raise ValueError("No finite validation loss")
    model.load_state_dict(weights)
    with torch.no_grad():
        codes = [{split: np.concatenate([net.encoder(x.to(device)).cpu().numpy() for x in volumes.split(32)])
                  for split, volumes in data.items()} for net in (model, twin)]
    return codes, {"epoch": best_epoch, "validation_loss": best}, weights


def train(bank, out, seed, epochs, device):
    ids = {f"ids_{split}": np.load(bank / f"{split}_ids.npy", allow_pickle=True).astype(str) for split in SPLITS}
    exports = [{f"code_{split}": [] for split in SPLITS} for _ in range(2)]
    metrics, weights = {}, {}
    for view in ("t1", "flair"):
        data = {split: images(bank / f"{split}_{view}.npy") for split in SPLITS}
        for split, volumes in data.items():
            if len(volumes) != len(ids[f"ids_{split}"]):
                raise ValueError(f"{view}/{split}: images and subject IDs differ in number")
        codes, metrics[view], weights[view] = fit(data, seed, epochs, device)
        for export, view_codes in zip(exports, codes):
            for split, values in view_codes.items():
                export[f"code_{split}"].append(values)
        print(view, metrics[view], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(weights, out / "models.pt")
    for name, export in zip(("trained", "untrained"), exports):
        np.savez_compressed(out / f"{name}.npz", **ids, **{k: np.stack(v) for k, v in export.items()})
    (out / "training.json").write_text(json.dumps({"seed": seed, "units": UNITS, "views": metrics}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    train(args.bank, args.out, args.seed, args.epochs, args.device)


if __name__ == "__main__":
    main()
