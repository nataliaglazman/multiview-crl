"""Stage 463: the list of networks and the question (rules: NOTES.md); read by export463.py, score463.py and recount463.py. No name starts with m: other stages' readers take it as one scan."""
STAGE, STUDIES, VIEWS = 463, ("SABRE", "EPAD", "PREVENTAD", "POPPY"), ("t1", "flair")
NAME = {"v": "contrastive, tuned, other splits (438)", "w": "autoencoder, tuned, other splits (438)", "t": "contrastive, tuned (404)", "u": "autoencoder, tuned (353)"}
FOUR, THREE = ("a42", "a1", "b42", "b1"), ("42", "1", "2")
COPIES = {"v": FOUR, "w": FOUR, "t": THREE, "u": THREE}
SAVED = {"t": "stage460/codes", "u": "stage460/codes"}  # codes there; readings in stage460/parts, bias in stage460/bias
FRESH = {192: "stage276/extra192", 96: "stage246/extra/bank"}  # the new people's scans
ALSO = ("bank_n4_192", "bank_n4_96")  # ADNI sets in which nobody may be, beside the networks' own
LATE = False  # the networks and their saved ADNI codes exist, so the job checks their checksums
OTHERS = ("va42_other", "wa42_other", "t42_other")
PARTS = {"split a": (0, 1), "split b": (2, 3)}  # copies described apart


def net(k, c):
    """What one new network must be: edge of the scans, ADNI set, run, step, folder of the runs, saved ADNI codes, autoencoder?, what its report says of small matches."""
    split, seed = c[0], c[1:]
    run = {"v": f"adni_n4_96_s438{split}_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s{seed}", "w": f"adni_n4_96_s438{split}_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s{seed}"}[k]
    return dict(edge=96, bank=f"stage418n2/{split}/bank_n4_96", run=run, seed=seed, step={"v": 20000, "w": 40000}[k], runs="stage438/runs", saved="stage438/exports", recon=k == "w", small=None)


NET = {f"{k}{c}": net(k, c) for k in "vw" for c in FOUR}
AUTO = "THE AUTOENCODER IS AHEAD: "
QUESTIONS = {"2 mm, both tuned, two other splits": ("v", "w", AUTO, (("CLEAR LEAD", .03), ("LEAD", .015)))}  # contrastive, autoencoder, words if the second is ahead, words and lines if the first is


def last_word(words):
    good = words["2 mm, both tuned, two other splits"] == "CLEAR LEAD"
    return "TUNED AGAINST TUNED, CONTRASTIVE'S CODE READS CLEARLY MORE IN OTHER STUDIES, WHICHEVER ADNI PEOPLE IT WAS TRAINED ON: " + ("YES" if good else "NO")
