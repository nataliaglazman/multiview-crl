"""Stage 438, before anything is sent: the settings that the rehearsal's eight runs recorded, against the real paper-split final runs they must equal (stage 404's T, stage 353's AE, seeds 42 and 1). Run arguments only:
keys and values, no participant's data. Every difference is printed and sorted into: the rules' own (the scan folder, the output folder), the rehearsal's (shorter runs), an option the older trainer did not have
(recorded as not set), and NOT ALLOWED.   python precheck438.py MOCK_ADNI     reads the real runs' arguments over ssh, read-only"""
import json
import subprocess
import sys
from pathlib import Path

HOST, REAL = "aicheadnode", "/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni"
REF = {"T": "stage404/runs/adni_n4_96_s404_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s{}/report.json", "AE": "runs/adni_n4_96_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s{}/report.json"}
SHORT, JOB = {"steps", "every", "code_batches", "resume_every"}, {"T": {"steps": "20000", "every": "2000", "code_batches": "500", "resume_every": "1000"}, "AE": {"steps": "40000", "every": "2000", "resume_every": "1000"}}

mock, bad, missing = Path(sys.argv[1]), [], object()
files = {f"{m} {i}": f.format(i) for m, f in REF.items() for i in (42, 1)}
ask = "import json; print(json.dumps({k: json.load(open('%s/' + f))['args'] for k, f in %r.items()}))" % (REAL, files)
real = json.loads(subprocess.run(["ssh", "-o", "BatchMode=yes", HOST, "python3", "-"], input=ask, capture_output=True, text=True, check=True).stdout)
for m in REF:
    for s in "ab":
        for i in (42, 1):
            run = (mock / f"stage438/DONE_{m}_{s}_s{i}").read_text().strip()
            mine, ref = json.loads((mock / f"stage438/runs/{run}/report.json").read_text())["args"], real[f"{m} {i}"]
            print(f"{m}, split {s}, seed {i}, against the real paper-split run: {len(ref)} settings there, {len(mine)} here")
            if str(ref["seed"]) != str(i) or any(str(ref.get(k)) != v for k, v in JOB[m].items()):
                bad.append(f"the job's own lengths are not the real run's: {m} {i} " + str({k: ref.get(k) for k in JOB[m]}))
            for k in sorted(set(mine) | set(ref)):
                a, b = mine.get(k, missing), ref.get(k, missing)
                if a is not missing and b is not missing and str(a) == str(b):
                    continue
                if k == "bank" and str(a).endswith(f"stage418n2/{s}/bank_n4_96") and str(b).endswith("adni/bank_n4_96") or k == "out" and str(a).endswith(f"stage438/runs/{run}"):
                    why = "the rules' own"
                elif k in SHORT:
                    why = "the rehearsal's; the job's is the real run's"
                elif k == "batch_size" and m == "AE" and b is missing and str(a) == "None":
                    why = "an option the older trainer did not have, not set"
                else:
                    why = "NOT ALLOWED"; bad.append(f"{m} {s} {i}: {k}")
                show = lambda v: "(no such setting)" if v is missing else str(v)
                print(f"   {k}: here {show(a)}; there {show(b)}   [{why}]")
print("SETTINGS CHECK 438", "FAILS " + str(bad) if bad else "PASSES")
