"""Supplemental stage 77 models. Only the list of checkpoints changes."""
from roster import D


def extra():
    for group, tag in (("suff", "abl_codebatch_predict1_suff1"), ("lean", "uni_suff1")):
        for seed in range(16,26):
            name = f"{group}_{seed}"
            stem = f"ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_{tag}_c8_20k_a100_s{seed}"
            yield group, seed, name, D / "runs" / stem


if __name__ == "__main__":
    import measure
    measure.runs = extra
    measure.main()
