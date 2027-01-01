"""Stage 472, the GPU job (rules: RULES.md): stage 352's 16 autoencoder parcels for AMIGO's people, by stage 425's export program. Nothing is trained.
  python export472.py --adni A --out O [--limit SECONDS]
d42: each parcel at the step of stage 352's main reading (its contrastive partner's stop); h42: step 20,000. Only the networks differ from stage 425; its checks E1 to E5 stay, E1 also asks for an autoencoder."""
import json

import numpy as np

import export425 as E

CODES, END = ["d42", "h42"], 20000
RUN = "adni_n4_192_F16_{}_codebatch_predict0_c32_20k_j3_aerecon_scanonly_s42"


def runs_of(job, code):
    stops = json.loads((job.adni / "stage330/joined.json").read_text())["F16_s42"]["stops"]
    if sorted(stops) != E.REGIONS:
        job.stop("E1: the list of steps does not hold the 16 parcels")
    return [(RUN.format(g), int(stops[g]) if code == "d42" else END, g) for g in E.REGIONS]


def load_nets(job, code, device):
    for run, step, _ in runs_of(job, code):
        f = job.adni / "runs" / run
        if not (f / "report.json").exists() or not (f / f"model_{step:05d}.pt").exists():
            job.stop(f"E1: {run} at step {step} is not there")
        a = json.loads((f / "report.json").read_text())["args"]
        if a.get("recon_only") != "True" or a["out"].rstrip("/").split("/")[-1] != run:
            job.stop(f"E1: {run} is not the autoencoder it is named after")
    return LOAD(job, code, device)


def saved(job, code):
    if code == "d42":
        files = [job.adni / "stage352/joined/Ap_s42.npz"]
    else:
        files = [job.adni / f"stage352/exports/{RUN.format(g)}_step{END:05d}.npz" for g in E.REGIONS]
    got = [np.load(f) for f in files]
    if any(not np.array_equal(d["ids_test"], got[0]["ids_test"]) for d in got):
        job.stop(f"E3: the parcels of {code} hold other people")
    x = {s: np.concatenate([d[f"code_{s}"] for d in got], axis=2) for s in ("train", "val", "test")}
    return x["test"], got[0]["ids_test"].astype(str), np.concatenate(list(x.values()), axis=1).std(1, keepdims=True)


LOAD = E.load_nets
E.CODES, E.runs_of, E.load_nets, E.saved = CODES, runs_of, load_nets, saved

if __name__ == "__main__":
    E.main()
