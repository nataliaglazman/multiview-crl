"""Stage 465: the networks (rules: NOTES.md); read by export465.py (through stage 463's export463.py), score465.py and recount465.py. No name starts with m: other stages' readers take it as one scan."""
STAGE, STUDIES, VIEWS = 465, ("SABRE", "EPAD", "PREVENTAD", "POPPY"), ("t1", "flair")
SEEDS = ("42", "1", "2")
NAME = {"t": "contrastive, tuned (404)", "u": "autoencoder, tuned (353)", "p": "contrastive, usual (333)", "q": "autoencoder, usual (344)", "z": "untrained"}
THEIRS = {"t": "n", "u": "t", "p": "s", "q": "q", "z": "u"}  # the letters of the same networks in adni/stage437, ADNI's saved box averages and codes
FRESH = {192: "stage276/extra192", 96: "stage246/extra/bank"}  # the new people's scans
RUN = {"t": "adni_n4_96_s404_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s{}", "u": "adni_n4_96_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s{}",
       "p": "adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s{}", "q": "adni_n4_96_codebatch_predict0_c512_20k_j1p5_aerecon_scanonly_s{}"}
NET = {f"{k}{s}": dict(edge=96, bank="bank_n4_96", run=r.format(s), seed=s, step=40000 if k == "u" else 20000, runs="stage404/runs" if k == "t" else "runs", recon=k in "uq", small=None) for k, r in RUN.items() for s in SEEDS}
ALL = [f"{k}{s}" for k in NAME for s in SEEDS]
