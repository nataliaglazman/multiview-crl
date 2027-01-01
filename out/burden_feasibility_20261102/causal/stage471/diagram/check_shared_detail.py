"""Checks what the technical diagram (shared_detail_ml.py) says against the training code itself (stage 418, attempt 25, folder l9). Random volumes in place of scans; prints sizes and gaps only.
  /home/ng24/miniconda3/envs/monai_env/bin/python check_shared_detail.py [NETWORK.pt] [FOLDER_OF_SCANS]"""
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, gaussian_gradient_magnitude, gaussian_laplace
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
C, D, REPO = HERE.parents[1], HERE.parents[2], HERE.parents[4]
sys.path[:0] = [str(p) for p in (C / "stage418/l9", C / "stage305", D / "causal/stage90", D, REPO / "out/regional_pilot_20261028/shim", REPO)]
import aim418  # noqa: E402
import fly418  # noqa: E402
import local415  # noqa: E402
import warm  # noqa: E402

T, B, SEED = warm.T, 6, 42
torch.set_num_threads(8)
rng = np.random.default_rng(0)
print("trainer", warm.__file__.split("causal/")[-1], warm.trainer_sha())

# ---- the recipe
args = warm.run_args()
print({k: getattr(args, k) for k in ("batch_size", "lr", "tau", "grad_clip", "standardize_code", "cross_view_negs_only", "contrastive_proj_dim")}, "AdamW weight decay", torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=args.lr).defaults["weight_decay"])

# ---- the two encoders, built as main() builds them
torch.manual_seed(SEED)
model = T.build_encoder(args)
pool = warm.ae_arm(model, SEED, 2, 96, 512)
warm.cut_residual_channel(model)
args.content_channels = 512
nets = (model.encoder, model.encoder_v1)
print("weights of one encoder", sum(p.numel() for p in nets[0].parameters()), "| same start", all(torch.equal(a, b) for a, b in zip(nets[0].parameters(), nets[1].parameters())), "| shared", any(a is b for a, b in zip(nets[0].parameters(), nets[1].parameters())))
with torch.no_grad():
    x, sizes = torch.zeros(1, 1, 96, 96, 96), []
    for layer in nets[0].net:
        x = layer(x)
        if not isinstance(layer, torch.nn.GELU):
            sizes.append(tuple(x.shape[1:]))
print("after each layer", sizes)

# ---- fixed detail numbers t: a made-up brain, made-up matrices; own version with scipy on one volume
shape = (96,) * 3
at = np.indices(shape).reshape(3, -1).T - 47.5
brain = np.flatnonzero(((at / (20, 24, 18)) ** 2).sum(1) <= 1)
mask = np.zeros(shape, bool)
mask.ravel()[brain] = True
grid = np.zeros(shape, bool)
grid[::2, ::2, ::2] = True
keep = mask & grid
n = 7 * int(keep.sum())
flies = []
for v in range(2):
    d = dict(kind="local", shape=np.array(shape), brain=brain, average=rng.normal(size=n), spread=rng.uniform(.5, 2, n), matrix=rng.normal(size=(n, 256)).astype(np.float32) / n**.5, middle=rng.normal(size=n).astype(np.float32), mean=rng.normal(size=256), sd=rng.uniform(.5, 2, 256))
    flies.append((fly418.Fly(d), d))
images = torch.from_numpy(rng.normal(size=(2 * B, 1, *shape)).astype(np.float32))


def t_of(volume, d):
    """The diagram's words: seven maps inside the brain, averaged nearby, every second voxel, z-scored and cut at 5, principal components at spread 1."""
    vol = np.where(mask, volume, 0)
    maps = [f(vol, s, mode="constant") for s in (.7, 1.4, 2.8) for f in (gaussian_gradient_magnitude, lambda a, s, mode: np.abs(gaussian_laplace(a, s, mode=mode)))] + [vol]
    norm = gaussian_filter(mask.astype(np.float32), 2.5, mode="constant")
    near = np.concatenate([gaussian_filter(np.where(mask, m, 0), 2.5, mode="constant")[keep] / norm[keep] for m in maps])
    z = np.clip((near - d["average"]) / d["spread"], -5, 5)
    return ((z - d["middle"]) @ d["matrix"] - d["mean"]) / d["sd"]


gap = max(float(np.abs(fly(images[v * B:v * B + 1])[0].numpy() - t_of(images[v * B, 0].numpy(), d)).max()) for v, (fly, d) in enumerate(flies))
print("t: largest gap between the training code and the diagram's words", f"{gap:.1e}", "| numbers a scan", flies[0][0](images[:1]).shape[1])

# ---- the loss: the training code's against the diagram's formula
lines = [(rng.normal(size=(256, 256)).astype(np.float32) / 16, rng.normal(size=256).astype(np.float32)) for _ in range(2)]
aim418.switch_on(0.0, [f for f, _ in flies], None, lines, None, say=lambda *a, **k: print("  the code says:", *a))
torch.manual_seed(1)
small = local415.SmallMatches(512, 32, np.full((256, 12**3), 1 / 12**3))
small.watch(nets)
for head in small.say:   # they start at 0; other values here, so that every part of the formula is tried
    print("  head starts at zero:", not head.weight.any() and not head.bias.any())
    torch.nn.init.normal_(head.weight, std=.02), torch.nn.init.normal_(head.bias, std=.1)
small.on = True
h = model._encode(images, 2, None)
small.on = False
code = pool(h)
pair = torch.stack(code[:, :512].chunk(2))
nce = T.contrastive_loss(code, model, args, torch.nn.CosineSimilarity(dim=-1), torch.nn.CrossEntropyLoss(), None)
total = nce + local415.WEIGHT * small(pair)

zhat = [(z - z.mean(0)) / (z.std(0) + 1e-6) for z in pair]
S = F.normalize(zhat[0], dim=1) @ F.normalize(zhat[1], dim=1).T / .1
own_nce = F.cross_entropy(S, torch.arange(B)) + F.cross_entropy(S.T, torch.arange(B))
with torch.no_grad():
    y = [flies[v][0](images[v * B:(v + 1) * B]) @ torch.from_numpy(lines[v][0]) + torch.from_numpy(lines[v][1]) for v in range(2)]
errors = [((zhat[v] @ small.say[v].weight.T + small.say[v].bias - y[v]) ** 2).mean() for v in range(2)]
own = own_nce + 4 * (errors[0] + errors[1])
print(f"InfoNCE {float(nce):.5f} against {float(own_nce):.5f} | total {float(total):.5f} against {float(own):.5f}")

# ---- who gets a gradient
total.backward()
moves = lambda ps: sorted({"yes" if p.grad is not None and float(p.grad.abs().max()) > 0 else "no" for p in ps})
print("gradient: encoder T1", moves(nets[0].parameters()), "FLAIR", moves(nets[1].parameters()), "heads", moves(small.say.parameters()), "heads of the unused small matches", moves([*small.ask.parameters(), *small.box.parameters()]))
print("the fixed part has weights that could be trained:", any(p.requires_grad for f, _ in flies for p in f.parameters()), "| its tables ask for a gradient:", any(b.requires_grad for b in [*flies[0][0].buffers(), small.w0, small.b0, small.w1, small.b1]))

if len(sys.argv) > 1:
    s = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
    print("saved network: step", s["step"], "| W", tuple(s["small"]["say.0.weight"].shape), "| A", tuple(s["small"]["w0"].shape), "| b", tuple(s["small"]["b0"].shape),
          "| encoders still alike:", torch.equal(s["model"]["encoder.net.0.weight"], s["model"]["encoder_v1.net.0.weight"]))
if len(sys.argv) > 2:
    L = Path(sys.argv[2])
    p, use = np.load(L / "people.npz"), np.load(L / "scan_rows.npy")
    where = np.searchsorted(use, p["rows"])[~p["held"]]
    for v in ("t1", "flair"):
        scans, there = np.load(L / f"scan_{v}.npy", mmap_mode="r"), np.zeros(shape)
        for i in where:
            there += scans[i] != 0
        k = int((there[::2, ::2, ::2] / len(where) >= .5).sum())
        print(f"{v}: brain voxels {int((there / len(where) >= .5).sum())}, on every second voxel {k}, times 7 = {7 * k} (mask of the {len(where)} training people on this computer; the network's comes from 1,121)")
