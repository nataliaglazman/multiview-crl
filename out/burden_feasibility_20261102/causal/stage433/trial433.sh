#!/bin/bash
# The two jobs on made-up people: a linked copy of stage 418's made-up checkout, with made-up markers that follow the made-up brain measures.   bash trial433.sh
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) OLD=/data/natalia/stage418_trial W=/data/natalia/stage433_trial D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
echo 600 > /proc/self/oom_score_adj; ulimit -c 0
[ -e "$W/checkout" ] && mv "$W" "${W}_$(date +%H%M%S)"
mkdir -p "$W"; cp -rs "$OLD/checkout" "$W/checkout" || exit 1
cd "$W/checkout" || exit 1
mkdir -p $D/stage433; cp "$S"/{RULES.md,bio433.py,again433.py,job433.sh} $D/stage433/
for s in 322/graph322 320/graph320; do [ -e "$D/stage$s.py" ] || { mkdir -p "$D/stage${s%/*}"; cp "$S/../stage$s.py" "$D/stage$s.py"; }; done
export PATH=$OLD/bin:$PATH PYTHONWARNINGS=ignore S409_TRAIN=250 S433_ANY=1 S433_JOBS=${1:-3} OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
"$PY" - "$D" <<'END' || exit 1
import csv, hashlib, sys
from datetime import date, timedelta
from pathlib import Path
import numpy as np
D = Path(sys.argv[1]); A = D / "adni"; sha = lambda b: hashlib.sha256(b).hexdigest()[:12]
rng = np.random.default_rng(3)
f2 = "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_{}_scanonly_s{}_step20000"
def copy(src, dst, noise):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists(): return
    with np.load(src) as d:
        x = {k: d[k] for k in d.files}
    for k in x:
        if k.startswith("code"): x[k] = x[k] + rng.normal(0, x[k].std() * noise, x[k].shape).astype(np.float32)
    import json
    m = json.loads(str(x["meta"])); m["run"] = dst.stem.rsplit("_step", 1)[0]; m["step"] = 20000; x["meta"] = np.array(json.dumps(m)); np.savez(dst, **x)
for s in (42, 1, 2):
    base = A / "stage333/exports" / (f2.format("", "aeenc", s) + ".npz")
    copy(base, A / "stage418p/exports" / (f2.format("aimlocal418_small256w0_", "aerecon", s) + ".npz"), .5)
    copy(base, A / "stage420/exports" / (f2.format("own256w4_", "aeenc", s) + ".npz"), .2)
    copy(base, A / "stage420/exports" / (f2.format("own256share_", "aerecon", s) + ".npz"), .4)
    copy(base, A / "stage421/exports" / f"adni_n4_192_codebatch_predict0_small256w4_c512_20k_j3_aeenc5_scanonly_s{s}_step20000.npz", .3)
import json
for q in ("333", "344", "415", "418p", "420", "421"):
    for f in sorted((A / f"stage{q}/exports").glob("*_step20000.npz")):
        with np.load(f) as d: x = {k: d[k] for k in d.files}
        x["meta"] = np.array(json.dumps({"run": f.stem.rsplit("_step", 1)[0], "step": 20000}))
        f.unlink(); np.savez(f, **x)
who = np.load(A / "stage384/ids.npy").astype(str); n = len(who)
with np.load(A / "stage384/local/people.npz") as d: rows, y = d["rows"], d["y"]
y = (y - y.mean(0)) / y.std(0); pull = rng.standard_normal(n); pull[rows] = y[:, :20].mean(1) / y[:, :20].mean(1).std()
anchors = {r["subject"]: r for r in csv.DictReader(open(A / "stage105/anchors.csv"))}
when = {s: date.fromisoformat(anchors[s]["t1_date"]) if s in anchors else date(2015, 5, 1) for s in who}
age = 73 + 7 * rng.standard_normal(n)
def write(p, head, body):
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.is_symlink(): p.unlink()
    with open(p, "w", newline="") as f: w = csv.writer(f); w.writerow(head); w.writerows(body)
m = [{**r, "split": "train" if i < 250 else "val"} for i, r in enumerate(csv.DictReader(open(A / "bank_n4_64/manifest.csv")))]
write(A / "bank_n4_96/manifest.csv", list(m[0]), [list(r.values()) for r in m])
for f in D.glob("stage*/adni_audit.py"):  # made-up sites: the made-up names have none
    x = f.read_text(); f.unlink(); f.write_text(x.replace('m["subject"][:3]', 'str(int(m["subject"][-5:]) % 9)'))
b = [when[s] - timedelta(days=365.25 * a) for s, a in zip(who, age)]
write(A / "stage112b/demographics.csv", ["PTID", "PTGENDER", "PTDOB", "PTEDUCAT"], [[s, 1 + i % 2, f"{q.month:02d}/{q.year}", 16] for i, (s, q) in enumerate(zip(who, b))])
write(A / "stage112b/apoe.csv", ["PTID", "GENOTYPE"], [[s, "3/4"] for s in who])
near = lambda s: (when[s] + timedelta(days=int(rng.integers(-150, 150)))).isoformat()
e = lambda: rng.standard_normal(n)
p, nf, ta, ra = .6 * pull + .3 * (age - 73) / 7 + .7 * e(), .5 * pull + e(), .6 * pull + .7 * e(), e()
blood, half, pet = rng.random(n) < .85, rng.random(n) < .85, rng.random(n) < .75
write(A / "stage115/upenn_plasma.csv", ["PTID", "EXAMDATE", "pT217_F", "AB42_AB40_F", "NfL_Q", "GFAP_Q"], [[who[i], near(who[i]), np.exp(.5 * p[i]), .09 + .008 * ra[i], np.exp(.4 * nf[i]) if half[i] else -4, 1] for i in range(n) if blood[i]])
write(A / "stage146/tables/tau_pet.csv", ["PTID", "SCANDATE", "TRACER", "qc_flag", "META_TEMPORAL_SUVR", "CTX_ENTORHINAL_SUVR"], [[who[i], near(who[i]), "FTP" if i % 20 else "MK6240", 2 if i % 25 else 0, np.exp(.1 * ta[i]), np.exp(.1 * (ta[i] + .5 * rng.standard_normal()))] for i in range(n) if pet[i]])
job = D / "stage433/job433.sh"; lines = job.read_text().splitlines()
for i, x in enumerate(lines):
    if x.startswith("check $") or x.startswith("check eval"):
        _, path, old = x.split(); real = Path(path.replace("$A", str(A)).replace("$D", str(D)))
        if not real.exists(): print("not here:", path); lines[i] = ""; continue
        if "/adni/" in str(real) or real.name in ("all371.py", "bias304.py", "adni_audit.py"): lines[i] = f"check {path} {sha(real.read_bytes())}"
        else: assert sha(real.read_bytes()) == old, (path, "is not the cluster's")
job.write_text("\n".join(lines).replace("sleep 10", "sleep 2") + "\n")
print("made-up people", n, flush=True)
END
(cd "$D/stage433" && sha256sum RULES.md bio433.py again433.py job433.sh > frozen.sha256)
(cd "$D/stage418u" && for f in frozen_u.sha256; do sha256sum -c --quiet $f || exit 1; done) || echo "stage 418's trial files differ from their list"
bash "$D/stage433/job433.sh" graph > "$W/graph.log" 2>&1 &
bash "$D/stage433/job433.sh" read > "$W/read.log" 2>&1
wait
cat "$W/graph.log" "$W/read.log"
