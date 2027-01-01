"""Synthetic inputs only. Use previous identities and never read any recovery label."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

S = Path(__file__).resolve().parent
OLD = S.parent/"stage378"
sys.path.insert(1, str(OLD))
from inventory import BANKS, KEYS, roster, digest  # noqa: E402

N, V, T = 1500, 500, 1000
SIDES = (4, 8, 16, 32, 64)
POOLS = (1, 2, 4, 8, 16)


def configure():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)


def source_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(2**23), b""):
            h.update(part)
    return h.hexdigest()


def cube_grid(x, side):
    # Group adjacent subcube means, flatten cube index in spatial (i,j,k) order.
    d = 64//side
    return x.reshape(len(x), d, 2, d, 2, d, 2).permute(0,1,3,5,2,4,6).reshape(len(x), -1, 8)


def one_view(bank, key):
    raw = torch.empty((3000,1,64,64,64), device="cuda", dtype=torch.float32)
    hashes = []
    for split, start, num in (("train",0,2000),("test",2000,1000)):
        f = bank/f"{split}_{key}.npy"
        x = np.load(f, mmap_mode="c")
        assert x.shape == (num,64,64,64)
        raw[start:start+num,0].copy_(torch.from_numpy(x))
        hashes.append(source_hash(f))
    cover = (raw[:N]!=0).float().mean(0, keepdim=True)
    for block in raw.split(100):
        mask = block!=0
        count = mask.sum((1,2,3,4),keepdim=True)
        block.sub_(block.sum((1,2,3,4),keepdim=True)/count).mul_(mask)
        block.div_((block.square().sum((1,2,3,4),keepdim=True)/count).sqrt())
    assert torch.isfinite(raw).all()
    grams, local, coverage = [], [], []
    for k in (1,2,4,8,16,32):
        if k>1:
            raw = F.avg_pool3d(raw,2)
            local.append(cube_grid(raw,2*k))
            coverage.append(F.avg_pool3d(cover,2*k).flatten())
        if k<=16:
            z = raw.flatten(1)
            # Accumulate in blocks to avoid loss of precision on the long dot product.
            g = torch.zeros((len(z),len(z)),dtype=torch.float64,device="cuda")
            for a in z.split(16384,dim=1):
                a = a-a[:N].mean(0)
                g.add_(a@a.T)
            grams.append((g+g.T)*.5)
    return torch.stack(grams),local,coverage,hashes


def prepare(b):
    data = [one_view(BANKS[b], key) for key in KEYS]
    gram = torch.stack([v[0] for v in data])
    patches, indices = [], []
    for j,k in enumerate(SIDES):
        keep = torch.minimum(data[0][2][j],data[1][2][j])>=(.20 if k<=16 else .10)
        assert keep.any()
        indices.extend([[k,i] for i in torch.where(keep)[0].tolist()])
        patches.append(torch.stack([v[1][j][:,keep] for v in data],1))
        print(b,k,int(keep.sum()),"of",len(keep))
    loc = torch.cat(patches,2)
    assert torch.isfinite(gram).all() and torch.isfinite(loc).all()
    dest = S/f"features_{b}.pt"
    torch.save(dict(gram=gram.cpu(),loc=loc.cpu(),indices=torch.tensor(indices),
                    sources=[v[3] for v in data],inputs=digest(S/"inputs.py")),dest)
    print(b,loc.shape,source_hash(dest),flush=True)


def features(b):
    a = torch.load(S/f"features_{b}.pt",map_location="cpu",weights_only=True)
    assert digest(S/"inputs.py")==a["inputs"]
    return a["gram"].cuda(),a["loc"].cuda(),a["indices"].cuda()


def code(row):
    group,seed,name,path,bank,f = row
    with np.load(OLD/"blind"/(name+".npz")) as z:
        expected = z["sources"].tolist()
    m = json.loads((OLD/"manifest.json").read_text())["models"][name]
    assert expected[0] == m["checkpoint"] == digest(path/"model.pt")
    assert m["measurement"] == digest(OLD/"blind"/(name+".npz"))
    assert expected[1]==digest(f)
    with np.load(f,allow_pickle=False) as z:
        x = np.concatenate([z["code_train"],z["code_test"]],axis=1)
    assert x.shape==(2,3000,8 if bank=="main" else 11)
    return torch.as_tensor(x,device="cuda",dtype=torch.float64)


if __name__ == "__main__":
    configure()
    assert len(list(roster()))==130
    for b in BANKS:
        prepare(b)
