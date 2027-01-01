# Runs on the lab PC; group results only. Per feature, contrastive and autoencoder at 512, 256 and 128 units, one scan and both. The 64-unit results are not opened.
import json, sys
W = json.load(open("/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage304/quick/out_widths/result.json"))
json.dump({w: {"names": W[w]["whole"]["names"], **{k: {a: [round(x, 4) for x in W[w]["whole"][k][a]] for a in ("R", "A", "delta", "lo", "hi")} for k in ("one", "both", "T1", "FLAIR")}, "mean_both": W[w]["whole"]["both"]["mean"], "wmh": {k: {a: W[w]["wmh"][k][a][0] for a in ("R", "A", "delta", "lo", "hi")} for k in ("one", "both")}} for w in ("512", "256", "128")}, sys.stdout)
