"""Stage 384's public networks: stage 252's rebuilt encoder (nets252.py, unchanged) with the four networks of the OpenMind benchmark. PC only for `export`.

    python nets384.py export PTH_DIR OFFICIAL_DIR OUT_DIR
Each file is loaded without running code from it, put strictly into the rebuilt encoder, and its maps are compared with the official code's; parity384.json holds the checksums and each network's
features for a made-up volume, which the cluster must reproduce."""
import json
import re
import sys
from pathlib import Path

import nets252 as N
import torch

NEW = {"om_simclr": ("SimCLR", "73651cd414eef131c3e9624b297cbd9cd1071960997e707c5c261ad52490c20b"), "om_voco": ("VoCo", "932fef808447607c59d38f379022542181b58e3e55a02c768f7ff4f863b343a9"),
       "om_mae": ("MAE", "7a847af785635335c00e711d16ff4d225d86ecd5992b14c059df2b520e3ee933"), "om_s3d": ("S3D", "a3816a18a843b2f37f087691e761979f5c3cb85366a1157cee18e2d989c2cd1a")}
N.KIND.update({k: "resenc" for k in NEW})
OLD = ("mae", "resenc_twin", "simclr")  # stage 252's: the first team's autoencoder, the random twin, the network whose features are saved


def encoder_weights(path):
    """nets252.encoder_weights for these files, which keep no training log. weights_only: no code from the file runs."""
    c = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    w = {k[len("encoder."):]: v.clone() for k, v in c["network_weights"].items() if k.startswith("encoder.")}
    plan = c["nnssl_adaptation_plan"]["pretrain_plan"]
    return w, {"trainer": c["trainer_name"], "dataset": plan["dataset_name"], "patch": plan["configurations"]["onemmiso"]["patch_size"], "scaling": plan["configurations"]["onemmiso"]["normalization_schemes"]}


def used(w):
    """The weights the official code ends up with. Every tensor is stored twice (X.conv.weight and X.all_modules.0.weight); the official modules share it, so the copy read last, all_modules, is the one used.
    In S3D's file the two differ: its first copy is the untrained start (every norm weight 1, every norm bias 0), left behind when training swapped the layers for sparse ones."""
    second = {k: re.sub(r"\.(conv|norm)\.(weight|bias)$", lambda m: f".all_modules.{'conv norm'.split().index(m[1])}.{m[2]}", k) for k in w if ".all_modules." not in k}
    assert all(b != a and b in w for a, b in second.items())
    return {a: w[b] for a, b in second.items()}, sum(not torch.equal(w[a], w[b]) for a, b in second.items())


def export(pth, official, out):
    out = Path(out)
    out.mkdir(parents=True)
    device, rep = "cuda", {"torch": torch.__version__, "networks": {}}
    torch.backends.cudnn.allow_tf32 = False
    for name, (file, sha) in NEW.items():
        path = Path(pth) / f"{file}.pth"
        assert N.sha256(path) == sha, f"{path} is not the published file"
        w, says = encoder_weights(path)
        net = N.build(name)
        kept, differ = used(w)
        assert (differ > 0) == (name == "om_s3d"), f"{name}: {differ} tensors are stored in two different copies"
        net.load_state_dict({k: v for k, v in kept.items() if not k.startswith(("stages.4.", "stages.5."))}, strict=True)
        gap = N.official_gap(official, w, net.to(device).eval(), device)
        assert gap <= N.OFFICIAL_TOL, f"{name}: off the official maps by {gap:.1e}"
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, out / f"{name}.pt")
        rep["networks"][name] = {"source": f"huggingface.co/MIC-DKFZ/ResEncL-OpenMind-{file}", "source_sha256": sha, "says": says, "official_gap": gap, "tensors with two different copies": differ, "sha256": N.sha256(out / f"{name}.pt"),
                                 "fingerprint": N.fingerprint(N.load(out, name, device), "resenc", device)}
        print(f"{name}: official gap {gap:.1e}, {rep['networks'][name]['sha256'][:12]}, says {says}, spread " + ", ".join(f"{k} {v['sd']:.3g}" for k, v in rep["networks"][name]["fingerprint"].items()), flush=True)
    (out / "parity384.json").write_text(json.dumps(rep, indent=1) + "\n")


if __name__ == "__main__":
    export(*sys.argv[2:])
