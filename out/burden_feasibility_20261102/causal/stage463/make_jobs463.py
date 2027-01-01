"""Writes the two job scripts of stage 463 or 464 (the folder it runs in) from stage 460's, with this stage's own files and checksums.   python make_jobs463.py"""
import hashlib
import re

import netlist as N

n, sha = N.STAGE, lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:12]
seen = {x.split()[1]: x for x in open("cluster_checks.txt").read().splitlines()}  # made on the cluster
NEW = sorted({w["bank"] for w in N.NET.values()} | set(N.ALSO))
LISTS = [f"$A/{d}/train_ids.npy" for d in N.FRESH.values()] + [f"$A/{b}/{s}_ids.npy" for b in NEW for s in ("train", "val", "test")] + [f"$A/{b}/bank_meta.json" for b in NEW] + ["$A/stage276/extra_keep.npy", "$A/stage425/people.npz"]
CODES = [f"$A/{w['saved']}/{w['run']}_step{w['step']:05d}.npz" for w in N.NET.values()]
KNOWN = [f"$A/{N.SAVED[k]}/{k}{s}.npz" for k in N.SAVED for s in N.COPIES[k]] + [f"$A/stage460/{d}/{k}{s}.npz" for d in ("parts", "bias") for k in N.SAVED for s in N.COPIES[k]]


def swap(t, *pairs):
    for a, b, k in pairs:
        assert t.count(a) == k, (a, t.count(a))
        t = t.replace(a, b)
    return t


def job(name, out, files, mine, *pairs):
    t = open(f"../stage460/{name}").read()
    L = t.splitlines(True)
    at = [i for i, x in enumerate(L) if x.startswith("check ") and ("$A/" in x or "$H/" in x)]
    L[at[0]:at[-1] + 1] = [seen[f] + "\n" for f in files] + [f"check $H/{f} {sha(f)}\n" for f in mine]
    t = swap("".join(L), *pairs)
    t = re.sub(r"stage460(?!/(codes|parts|bias))", f"stage{n}", t).replace("tage 460", f"tage {n}").replace("make_jobs460.py", "make_jobs463.py")
    open(out, "w").write(t)


if __name__ == "__main__":
    job("job_export460.sh", f"job_export{n}.sh", LISTS + ([] if N.LATE else CODES), ("NOTES.md", "netlist.py", "export463.py"), ("the codes of 24 saved networks", f"the codes of {len(N.NET)} networks", 1), ('{"export460": "stage460", "nets460": "stage460"', '{"export463": "stage460", "netlist": "stage460"', 1), ('"$H/export460.py"', '"$H/export463.py"', 1))
    job("job_score460.sh", f"job_score{n}.sh", ["$A/stage425/people.npz", *KNOWN], ("NOTES.md", "netlist.py", "score463.py", "recount463.py"), ("'score460': 'stage460', 'nets460': 'stage460'", "'score463': 'stage460', 'netlist': 'stage460'", 1), ('"$H/score460.py"', '"$H/score463.py"', 1), ('"$H/recount460.py"', '"$H/recount463.py"', 2), ("--jobs 9", f"--jobs {min(len(N.NET), 8)}", 1))
    print("written")
