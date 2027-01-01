"""Stage 469: the list of networks and the questions (rules: NOTES.md); read by stage 463's export463.py, score463.py and recount463.py. No name starts with m: other stages' readers take it as one scan."""
STAGE, STUDIES, VIEWS = 469, ("SABRE", "EPAD", "PREVENTAD", "POPPY"), ("t1", "flair")
NAME = {"o": "contrastive, one match + small matches (420)", "j": "autoencoder, equally hard small matches (462)", "k": "small matches only (462)", "e": "autoencoder, easier small matches (420)"}
THREE = ("42", "1", "2")
COPIES = dict.fromkeys(NAME, THREE)
SAVED = {"o": "stage460/codes", "e": "stage460/codes"}  # codes there; readings in stage460/parts, bias in stage460/bias
FRESH = {192: "stage276/extra192", 96: "stage246/extra/bank"}  # the new people's scans
ALSO = ("bank_n4_192", "bank_n4_96")  # ADNI sets in which nobody may be, beside the networks' own
LATE = False  # the networks and their saved ADNI codes exist, so the job checks their checksums
OTHERS = ("j42_other", "k42_other", "o42_other")
PARTS = {}  # no groups of copies described apart
RUN = {"j": "adni_n4_96_codebatch_predict0_auto462_own256share_c512_20k_j1p5_aerecon_scanonly_s{}", "k": "adni_n4_96_codebatch_predict0_local462_own256w4_c512_20k_j1p5_aeenc_scanonly_s{}"}
SMALL = {"j": "own scan, second look, reconstruction, schedule ", "k": "own scan, second look, local only, weight 4.0"}


def net(k, s):
    """What one new network must be: edge of the scans, ADNI set, run, step, folder of the runs, saved ADNI codes, autoencoder?, what its report says of small matches."""
    return dict(edge=96, bank="bank_n4_96", run=RUN[k].format(s), seed=s, step=20000, runs="stage462/runs", saved="stage462/exports", recon=k == "j", small=SMALL[k])


NET = {f"{k}{s}": net(k, s) for k in "jk" for s in THREE}
LEVELS = (("LEAD", .015),)
MAIN = "2 mm, equally hard small matches in both"
QUESTIONS = {MAIN: ("o", "j", "THE AUTOENCODER IS AHEAD: ", LEVELS), "2 mm, does the whole-brain T1-FLAIR match add to small matches": ("o", "k", "SMALL MATCHES ALONE ARE AHEAD: ", LEVELS), "2 mm, described only, small matches alone minus the autoencoder": ("k", "j", "THE AUTOENCODER IS AHEAD: ", LEVELS)}


def last_word(words):
    return "WITH EQUALLY HARD SMALL MATCHES IN BOTH, CONTRASTIVE'S CODE READS MORE IN OTHER STUDIES TOO: " + ("YES" if words[MAIN] == "LEAD" else "NO")
