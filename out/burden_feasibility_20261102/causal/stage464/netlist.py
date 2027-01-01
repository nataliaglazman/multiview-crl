"""Stage 464, AMIGO: the list of networks and the questions (rules: NOTES.md); read by stage 463's export463.py, score463.py and recount463.py. No name starts with m: other stages' readers take it as one scan."""
STAGE, STUDIES, VIEWS = 464, ("SABRE", "EPAD", "PREVENTAD", "POPPY"), ("t1", "flair")
NAME = {"g": "1 mm, contrastive, small matches within a scan (464)", "b": "1 mm, autoencoder, small matches within a scan (427)", "n": "1 mm, contrastive, small T1-FLAIR matches (421)"}
THREE = ("42", "1", "2")
COPIES = {k: THREE for k in NAME}
SAVED = {"b": "stage460/codes", "n": "stage425/codes"}  # codes there; readings in stage460/parts, bias in stage460/bias
FRESH = {192: "stage276/extra192", 96: "stage246/extra/bank"}  # the new people's scans
ALSO = ("bank_n4_192", "bank_n4_96")  # ADNI sets in which nobody may be, beside the networks' own
LATE = True  # the networks don't exist when the rules are frozen: the job can't know their codes' checksums
OTHERS = ("g42_other", "b42_other", "n42_other")
PARTS = {}
NET = {f"g{s}": dict(edge=192, bank="bank_n4_192", run=f"adni_n4_192_codebatch_predict0_unmoved256w4_c512_20k_j3_aeenc5_scanonly_s{s}", seed=s, step=20000, runs="runs", saved="stage464/exports", recon=False, small="own scan, unmoved, weight 4.0") for s in THREE}
AUTO = "THE AUTOENCODER IS AHEAD: "
FIRST, SECOND = "1 mm, small matches within a scan in both", "1 mm contrastive, answers from the own scan minus from the other scan"
QUESTIONS = {FIRST: ("g", "b", AUTO, (("LEAD", .015),)), SECOND: ("g", "n", "ANSWERS FROM THE OTHER SCAN ARE AHEAD: ", (("LEAD", .015),))}  # first network, second, words if the second is ahead, words and lines if the first is


def last_word(words):
    return f"IT MATTERS WHICH SCAN ANSWERS: {'YES' if words[SECOND].endswith('LEAD') and not words[SECOND].endswith('SMALL LEAD') else 'NOT SHOWN'}"


def together(amigo, adni):
    """The sentence of NOTES.md from the words for the first question on AMIGO and on ADNI."""
    if amigo == "LEAD" and adni in ("LEAD", "SMALL LEAD"):
        return "CONTRASTIVE LEADS AT 1 MM TOO, WITH THE SAME KIND OF SMALL MATCHES IN BOTH"
    return "A SMALL LEAD AT 1 MM" if {amigo, adni} <= {"LEAD", "SMALL LEAD"} else "NO LEAD SHOWN AT 1 MM"
