"""Stage 492, part B: the networks whose codes export463.py (stage 463's program, as it is) makes for stage 425's people: three copies of the new network. The rest is what stage 463's score463.py and recount463.py want to see when they are
loaded; this stage reads with other492.py and recount492b.py and uses their functions only. No name starts with m."""
STAGE, STUDIES, VIEWS = 492, ("SABRE", "EPAD", "PREVENTAD", "POPPY"), ("t1", "flair")
THREE = ("42", "1", "2")
FRESH = {192: "stage276/extra192", 96: "stage246/extra/bank"}   # the new people's scans; the 2 mm ones are used, the 1 mm ones show that the rows belong to the same people
ALSO = ("bank_n4_192", "bank_n4_96")   # ADNI sets in which nobody may be
RUN = "adni_n4_96_codebatch_predict0_aimalign481_c512_20k_j1p5_aeenc_scanonly_s{}"
NET = {f"k{s}": dict(edge=96, bank="bank_n4_96", run=RUN.format(s), seed=s, step=20000, runs="runs", saved="stage481/exports" if s == "42" else "stage487/exports", recon=False, small="1.0") for s in THREE}
NAME = {"k": "new network", "p": "usual contrastive"}
COPIES, SAVED, OTHERS, QUESTIONS = dict.fromkeys(NAME, THREE), {"p": "stage460/codes"}, (), {}
