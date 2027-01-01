"""Stage 479: the networks and the questions (rules: RULES.md); read by export479.py, stage 463's score463.py and recount463.py, change479.py and answer479.py. No name starts with m: other stages' readers take it as one scan.
"NP": the directions that a made-up brightness curve and move add, learned from 500 of ADNI's training people as in the paper (stage 418, styleout418.py), taken out of the code."""
STAGE, STUDIES, VIEWS = 479, ("SABRE", "EPAD", "PREVENTAD", "POPPY"), ("t1", "flair")
NAME = {"n": "LD, then NP", "l": "LD", "p": "usual contrastive", "w": "usual, then NP", "c": "autoencoder + LD, then NP", "a": "autoencoder + LD", "o": "small matches, own scan (420)", "r": "small matches, own scan, then NP",
        "s": "small matches, other scan (415)", "v": "small matches, other scan, then NP"}
THREE = ("42", "1", "2")
COPIES = dict.fromkeys(NAME, THREE)
SAVED = dict.fromkeys("pos", "stage460/codes")   # codes there; readings in stage460/parts, bias in stage460/bias
AFTER = {"n": "l", "w": "p", "c": "a", "r": "o", "v": "s"}   # a code after NP, and the code it is made of
FRESH = {96: "stage246/extra/bank"}   # the new people's scans
ALSO = ("bank_n4_192", "bank_n4_96")   # ADNI sets in which nobody may be
LATE = False
OTHERS = ("n42_other", "l42_other", "p42_other")
PARTS = {}
LD, END = "adni_n4_96_codebatch_predict0_aimlocal418_small256w0_c512_20k_j1p5_{}_scanonly_s{}", "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_aeenc_scanonly_s{}"
# folder of the saved ADNI codes, name of the run, what its report says of small matches, autoencoder?
RUN = {"l": ("stage418p/exports", LD.format("aeenc", "{}"), "1.0", False), "a": ("stage418p/exports", LD.format("aerecon", "{}"), "1.0", True), "p": ("stage333/exports", END.format("", "{}"), None, False),
       "o": ("stage420/exports", END.format("own256w4_", "{}"), "own scan", False), "s": ("stage415/exports", END.format("small256w4_", "{}"), "4.0", False)}


def net(k, s):
    saved, run, small, recon = RUN[AFTER.get(k, k)]
    return dict(edge=96, bank="bank_n4_96", run=run.format(s), seed=s, step=20000, runs="runs", saved=saved, recon=recon, small=small)


NET = {f"{k}{s}": net(k, s) for k in NAME if k not in SAVED for s in THREE}   # the codes that this stage makes
CODED = {f"{k}{s}": net(k, s) for k in RUN for s in THREE}   # the networks that are run
LEVELS = (("LEAD", .015),)
Q1, Q2, Q4 = "1: LD after NP minus the usual network as it is", "2: LD after NP minus LD", "4: after NP, LD in the contrastive network minus LD in the autoencoder"
AUTO = "THE AUTOENCODER IS AHEAD: "
QUESTIONS = {Q1: ("n", "p", "THE USUAL NETWORK IS AHEAD: ", LEVELS), Q2: ("n", "l", "LD BEFORE NP IS AHEAD: ", LEVELS), Q4: ("n", "c", AUTO, LEVELS),
             "described: LD minus the usual network, both as they are": ("l", "p", "THE USUAL NETWORK IS AHEAD: ", LEVELS), "described: LD minus LD in the autoencoder, both as they are": ("l", "a", AUTO, LEVELS),
             "described: LD after NP minus small matches (own scan) after NP": ("n", "r", "SMALL MATCHES ARE AHEAD: ", LEVELS), "described: LD after NP minus small matches (other scan) after NP": ("n", "v", "SMALL MATCHES ARE AHEAD: ", LEVELS),
             "described: the usual network, after NP minus as it is": ("w", "p", "AS IT IS, IT IS AHEAD: ", LEVELS)}


def last_word(words):
    return "THE WORDS OF QUESTIONS 1 TO 3 ARE IN answer.txt; QUESTION 4: " + words[Q4]
