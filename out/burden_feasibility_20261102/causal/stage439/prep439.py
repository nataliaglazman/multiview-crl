"""Stage 439: public scans prepared like the ADNI scans (rules: RULES.md). No network is used here.

  python prep439.py run WHICH [--workers 4]     WHICH: trial (three scans), main, more
Steps and settings are longitudinal_preproc.py's (RAS, reg_aladin -rigOnly to MNI on the processor, reg_resample, BET -f 0.5 -g 0, SynthStrip 1.6 on BET's
output) and then adni_bank.prepare with bank_n4_96's (N4 inside the mask, 2 mm, 96 box, mean 0 and spread 1 inside the brain). T1 and FLAIR each alone.
Everything is written under /data/natalia/stage439; the large steps are deleted as soon as the 2 mm scan is saved. Scans already done are skipped. Before each scan it waits while /home has under 1.5 GB free, /tmp under 2 GB or /data under 40 GB.
"""
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
D = Path(__file__).resolve().parents[2]
R = Path("/data/natalia/stage439")
os.environ["TMPDIR"] = tempfile.tempdir = str(R / "tmp")
sys.path[:0] = [str(D), str(D.parents[1])]
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402

import adni_bank as AB  # noqa: E402
import longitudinal_preproc as LP  # noqa: E402

SETTINGS = {"bias_correction": "n4", "k": 2, "res": 96, "spacing": 2}


def name_of(r):
    return "_".join((r["set"], r["subject"], r["condition"], r["repeat"], r["view"]))


def rows(which):
    a = list(csv.DictReader(open(R / "scans.csv")))
    main = [r for r in a if (r["set"] == "A" and r["repeat"] == "1") or r["condition"] in ("standard", "headmotion2")]
    if which == "trial":
        one = [r for r in main if r["condition"] == "NOT1ACH"][:2] + [r for r in main if r["condition"] == "headmotion2"][:1]
        return one
    # by person, both sets in turn, so that a stop in the night leaves whole people
    order = {}
    for r in main:
        order.setdefault((r["set"], r["subject"]), len(order))
    if which == "main":
        nth = {s: {p: i for i, p in enumerate(x for x in order if x[0] == s)} for s in "AB"}
        return sorted(main, key=lambda r: (nth[r["set"]][r["set"], r["subject"]] / (20 if r["set"] == "A" else 148), r["key"]))
    done = {r["key"] for r in main}
    return [r for r in a if r["key"] not in done]


def call(cmd, **kw):
    r = subprocess.run([str(x) for x in cmd], capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise RuntimeError(f"{Path(str(cmd[0])).name} exit {r.returncode}: {r.stderr[-300:]}")


def space():
    """Waits, with a line in the log, while a disk is nearly full."""
    said = False
    while (low := [f"{p} {shutil.disk_usage(p).free / 1e9:.1f} GB" for p, g in (("/home", 1.5e9), ("/tmp", 2e9), ("/data", 40e9)) if shutil.disk_usage(p).free < g]):
        if not said:
            print(f"{time.strftime('%H:%M')} PAUSED: too little space: {', '.join(low)}", flush=True)
            said = True
        time.sleep(60)
    if said:
        print(f"{time.strftime('%H:%M')} goes on", flush=True)


def one(r):
    out, src, t0 = R / "prep" / f"{name_of(r)}.npz", R / "raw" / r["key"], time.time()
    if out.exists():
        return "was there"
    waited = 0
    while not src.exists():  # the download runs beside this
        time.sleep(20)
        waited += 20
        if waited > 7200:
            return f"FAILED {r['set']} {r['condition']}: the scan never arrived"
    space()
    t = Path(tempfile.mkdtemp(prefix="prep_", dir=R / "tmp"))
    try:
        ras, aff, reg, bet, mask = t / "a_RAS.nii.gz", t / "aff.txt", t / "reg.nii.gz", t / "brain", t / "mask.nii.gz"
        nib.save(nib.as_closest_canonical(nib.load(src)), ras)
        env = dict(os.environ, OMP_NUM_THREADS="1")
        call([LP.REG_ALADIN, "-aff", aff, "-flo", ras, "-nac", "-omp", "1", "-platf", "0", "-ref", LP.MNI, "-res", reg, "-rigOnly"], env=env, cwd=t)
        call([LP.REG_RESAMPLE, "-flo", ras, "-inter", "1", "-omp", "1", "-ref", LP.MNI, "-trans", aff, "-res", reg], env=env, cwd=t)
        fsl = dict(env, FSLDIR=LP.FSLDIR, FSLOUTPUTTYPE="NIFTI_GZ", PATH=f"{LP.FSLDIR}/share/fsl/bin:{LP.FSLDIR}/bin:" + os.environ["PATH"])
        call([f"{LP.FSLDIR}/bin/bet", reg, bet, "-f", "0.5", "-g", "0"], env=fsl)
        call(["docker", "run", "--rm", "--cpus", "1", "-e", "OMP_NUM_THREADS=1", "--user", f"{os.getuid()}:{os.getgid()}", "-v", f"{t}:/work", LP.SYNTHSTRIP, "-i", "/work/brain.nii.gz", "-o", "/work/stripped.nii.gz", "-m", "/work/mask.nii.gz"])
        item = {AB.VIEWS[r["view"]][0]: str(t / "brain.nii.gz"), AB.VIEWS[r["view"]][1]: str(mask)}
        x, cut = AB.prepare(item, r["view"], SETTINGS)
        m = nib.load(mask)
        ml = float((m.get_fdata() > 0.5).sum() * np.prod(m.header.get_zooms()[:3]) / 1000)
        raw = nib.load(src)
        part = out.with_name("." + out.name)
        np.savez_compressed(part, x=x.astype(np.float16), ml=ml, cut=cut, shape=raw.shape, zooms=raw.header.get_zooms()[:3], seconds=time.time() - t0 - waited)
        os.replace(part, out)
        return "done"
    except Exception as e:  # noqa: BLE001
        return f"FAILED {r['set']} {r['condition']} {r['view']}: {e} {traceback.format_exc()[-200:] if not isinstance(e, RuntimeError) else ''}"
    finally:
        shutil.rmtree(t, ignore_errors=True)


if __name__ == "__main__":
    which, workers = sys.argv[2], int(sys.argv[4]) if len(sys.argv) > 4 else 4
    todo, t0, c = rows(which), time.time(), {}
    with ProcessPoolExecutor(workers) as pool:
        for i, res in enumerate(pool.map(one, todo), 1):
            c[res.split(" ")[0]] = c.get(res.split(" ")[0], 0) + 1
            if res.startswith(("FAILED", "STOPPED")) or i % 20 == 0 or i == len(todo):
                print(f"{time.strftime('%H:%M')} {i}/{len(todo)} {(time.time() - t0) / 60:.0f} min {json.dumps(c)} {res if res[0] in 'FS' else ''}", flush=True)
    print(f"PREPARED {which} {json.dumps(c)}", flush=True)
