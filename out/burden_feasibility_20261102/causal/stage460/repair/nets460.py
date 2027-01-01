"""Stage 460: the eleven kinds of network, three copies each (rules: NOTES.md). One list for the export, the scoring and the second program. A letter is never m: other stages' readers take a name that starts with m as one scan."""
SEEDS, STUDIES, VIEWS = (42, 1, 2), ("SABRE", "EPAD", "PREVENTAD", "POPPY"), ("t1", "flair")
ONE, TWO = "adni_n4_192_codebatch_predict0_{}c512_20k_j3_{}5_scanonly_s{{}}", "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_{}_scanonly_s{{}}"
# letter: name, edge of the scans (192: 1 mm, 96: 2 mm), run, step, folder of the runs, saved ADNI codes, autoencoder?, what report.json says of the small matches
OLD = {"n": "1 mm, contrastive, small T1-FLAIR matches (421)", "c": "1 mm, contrastive, one match (276)", "a": "1 mm, autoencoder (344)"}  # codes and readings of stage 425
NEW = {
    "b": ("1 mm, autoencoder, small matches within a scan (427)", 192, ONE.format("own256share_", "aerecon"), 20000, "runs", "stage427/exports", True, "own scan, unmoved, share"),
    "o": ("2 mm, contrastive, small matches within a scan (420)", 96, TWO.format("own256w4_", "aeenc"), 20000, "runs", "stage420/exports", False, "own scan, second look, weight"),
    "e": ("2 mm, autoencoder, small matches within a scan (420)", 96, TWO.format("own256share_", "aerecon"), 20000, "runs", "stage420/exports", True, "own scan, same look, share"),
    "s": ("2 mm, contrastive, small T1-FLAIR matches (415)", 96, TWO.format("small256w4_", "aeenc"), 20000, "runs", "stage415/exports", False, "4.0"),
    "p": ("2 mm, contrastive, one match (333)", 96, TWO.format("", "aeenc"), 20000, "runs", "stage333/exports", False, None),
    "q": ("2 mm, autoencoder (344)", 96, TWO.format("", "aerecon"), 20000, "runs", "stage344/exports", True, None),
    "t": ("2 mm, contrastive, tuned (404)", 96, "adni_n4_96_s404_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s{}", 20000, "stage404/runs", "stage404/exports", False, None),
    "u": ("2 mm, autoencoder, tuned (353)", 96, "adni_n4_96_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s{}", 40000, "runs", "stage353/exports", True, None),
}
NAME = OLD | {k: v[0] for k, v in NEW.items()}
ORDER = "ncabosepqtu"
BANK = {192: ("bank_n4_192", "stage276/extra192"), 96: ("bank_n4_96", "stage246/extra/bank")}  # ADNI's scans, the new people's scans
QUESTIONS = {"question 1, 1 mm, small matches in both": ("n", "b"), "question 2, 2 mm, own-scan small matches in both": ("o", "e"), "question 3, 2 mm, both tuned": ("t", "u")}
ADDED = {"1 mm, autoencoder": ("b", "a"), "2 mm, contrastive, own-scan matches": ("o", "p"), "2 mm, contrastive, T1-FLAIR matches": ("s", "p"), "2 mm, autoencoder, own-scan matches": ("e", "q")}
CODES = [f"{k}{s}" for k in NEW for s in SEEDS]
