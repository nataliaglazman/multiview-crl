"""Stage 424, before anything is sent: the settings that the rehearsal's runs of E, F and H recorded, against the real saved runs they must equal (stage 404's D and stage 353's C). Run arguments only: keys and
values, no participant's data. Every difference is printed and sorted into: the rules' own (batch size, neighbours), the rehearsal's (shorter, made-up paths), and NOT ALLOWED.
   python precheck424.py MOCK_ADNI [RUN ...]         reads the real runs' arguments over ssh, read-only"""
import json
import subprocess
import sys
from pathlib import Path

HOST, REAL = "aicheadnode", "/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni"
TUNE = {"D": "stage404/runs/adni_n4_96_s404tune_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s42/report.json", "C": "runs/adni_n4_96_s353tune_uniform_lr3e4_predict0_c512_20k_j1p5_aerecon_scanonly_s42/report.json"}
FINAL = {"D": "stage404/runs/adni_n4_96_s404_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s42/report.json", "C": "runs/adni_n4_96_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s42/report.json"}
RULES = {"E": {"batch_size": "128", "code_neighbours": "127"}, "F": {"batch_size": "256", "code_neighbours": "255"}, "H": {"batch_size": "64"}}
SHORT = {"steps", "every", "code_batches", "resume_every", "bank", "out", "device"}

mock = Path(sys.argv[1])
ask = "import json; print(json.dumps({k: json.load(open('%s/' + f))['args'] for k, f in %r.items()}))"
real = {turn: json.loads(subprocess.run(["ssh", "-o", "BatchMode=yes", HOST, "python3", "-"], input=ask % (REAL, files), capture_output=True, text=True, check=True).stdout) for turn, files in (("tune", TUNE), ("final", FINAL))}
bad, missing = [], object()
for name in sys.argv[2:] or ("tune_E", "tune_F", "tune_H", "final_E_s42", "final_H_s42"):
    turn, arm = name.split("_")[:2]
    run = (mock / "stage424" / f"DONE_{name}").read_text().strip()
    mine, ref = json.loads((mock / f"stage424/runs/{run}/report.json").read_text())["args"], real[turn]["C" if arm == "H" else "D"]
    print(f"{name} against the real {'autoencoder run of set-up C' if arm == 'H' else 'contrastive run of set-up D'} ({turn}): {len(ref)} settings there, {len(mine)} here")
    seen = set()
    for k in sorted(set(mine) | set(ref)):
        a, b = mine.get(k, missing), ref.get(k, missing)
        if a is not missing and b is not missing and str(a) == str(b):
            continue
        seen.add(k)
        if k in RULES[arm] and str(a) == RULES[arm][k]:
            why = "the rules' own"
        elif k in SHORT:
            why = "the rehearsal's"
        else:
            why = "NOT ALLOWED"; bad.append(f"{name}: {k}")
        show = lambda v: "(no such setting)" if v is missing else str(v)
        print(f"   {k}: here {show(a)}; there {show(b)}   [{why}]")
    if set(RULES[arm]) - seen:
        bad.append(f"{name}: {set(RULES[arm]) - seen} does not differ")
print("SETTINGS CHECK 424", "FAILS " + str(bad) if bad else "PASSES")
