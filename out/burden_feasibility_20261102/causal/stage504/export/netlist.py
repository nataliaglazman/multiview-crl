"""Stage 504: the networks whose codes export463.py (stage 463's program, as it is) makes for stage 425's people: three copies of the new network at 1 mm (stage 493, part 2). Only the export uses this list; the scoring uses stage 492's."""
STAGE, STUDIES, VIEWS = 504, ("SABRE", "EPAD", "PREVENTAD", "POPPY"), ("t1", "flair")
FRESH = {192: "stage276/extra192", 96: "stage246/extra/bank"}   # the new people's scans; the 1 mm ones are used, the 2 mm ones show that the rows belong to the same people
ALSO = ("bank_n4_192", "bank_n4_96")   # ADNI sets in which nobody may be
RUN = "adni_n4_192_codebatch_predict0_aimalign493_c512_20k_j3_aeenc5_scanonly_s{}"
NET = {f"f{s}": dict(edge=192, bank="bank_n4_192", run=RUN.format(s), seed=s, step=20000, runs="runs", saved="stage493/net/exports", recon=False, small="1.0") for s in ("42", "1", "2")}   # f: fine
