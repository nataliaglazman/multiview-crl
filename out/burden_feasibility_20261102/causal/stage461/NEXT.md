# The experiment I would run next

This is a proposal. It has not been submitted. Keep the number of people fixed. Use the same grid for everyone. No factor labels, lesion masks or selected regions enter training or model selection. Each scan exports one 512-number code. All measurements use the same code and reader.

## The smallest informative comparison

Start at 2 mm. Preserve the 256 region queries from the final code and the global T1–FLAIR match. For an input made by moving a scan, obtain each local target by moving the **same original scan** again, independently. Keep the second pass trainable. The 2 mm contrastive run already does this. The missing comparison is an autoencoder given the same independent second pass. Add a model with just that local task to find out what either whole-brain loss contributes.

| Whole-brain task | Local answer | What this tests |
|---|---|---|
| Match T1 with FLAIR | Independently moved same scan | Candidate |
| Reconstruct the clean scan | Independently moved same scan | Whether matching across scans adds more than reconstruction |
| None | Independently moved same scan | Whether the global task adds anything |
| Match T1 with FLAIR | Other scan type | Does moving local targets within one scan improve on current cross-scan training? |

1. Use three paired initialisations, identical people, encoder, 512 outputs, 20,000 updates, batch size 32, same movement distribution, random streams and neighbourhood selection rule. Use the same pairs of movement draws for the first three arms. Track the changing batch membership because the neighbourhoods depend on the code. Run the same GPU type. Measure the actual local-to-global gradient ratio of the within-scan contrastive reference at saved checkpoints using training data alone. The old ratio of 13 was measured on the cross-scan reference. Apply the within-scan reference schedule to reconstruction. For local only, use the same local coefficient and no global loss. Record the code and early-layer gradient norms separately.
2. First use existing contrastive runs where the inputs and settings match. Reproduce their saved numbers before interpreting a difference. If changing the optimiser or sampling, retrain all arms. Track compute as well as width. Check shuffled readers, held-out local accuracy, and sensitivity to scanner and movement. The second look can reward persistent scanner details as well as anatomy.
3. Keep the existing whole-measure score alongside a **primary** test on the 253 residuals with both scans. Use the four equal family weights and the same 1,000 paired draws. Call a practical advantage over reconstruction only at +.015 or more, a positive lower 95% bound and three positive seed differences. Also require the candidate to beat local-only training to credit the global match, and to preserve its absolute result against today's best code. Do not promote a larger gap caused by weakening the comparator. Report the faintest 64, whole measures, both individual scans, and each family's losses. Keep bias separate. For a claim about adjustment, ask for .010 less bias with a positive lower bound under the gentler adjustment and the same direction under the usual one.
4. The familiar 272 people give a screening result. Repeat the comparison on fixed alternative splits before a claim. Refit all unsupervised preprocessing on each training split. If the global match contributes, transfer the same design to 1 mm. There the saved local autoencoder uses an unmoved answer, so a new independently moved autoencoder is needed for that comparison.

## What would change the decision?

- If a local-only model matches both, the evidence favours the local task. Use it as the reference for future training ideas. Dropping the global match would change the interpretation of the code as shared between scans.
- If the strongest advantage is on one scan, test the practical setting where a scan type is missing. State this endpoint before fitting. Do not substitute that endpoint for the two-scan result.
- If T1 improves and FLAIR loses detail, first join T1 from the existing within-scan run to FLAIR from the cross-scan run on the same people, using identical width. Include the reverse pairing and same-method pairs across seeds to measure the gain from mixing runs alone. This diagnostic uses no factor-specific readout. It would take two trained models, so any advantage would need confirmation in a single network. The T1-derived reference measures make a separate source of targets especially important.

## Lower priorities

Smaller boxes lost .017 at 2 mm, and doubling width from 512 to 1,024 added only .007 without a matched wider autoencoder ([box sizes](../stage430/RESULTS.md), [code width](../stage428/RESULTS.md)). Restricting the contrastive choice to similar groups of four changed faint recovery by .00024 in a different setup ([stage 435](../stage435/NOTES.md)). The projection head reduced memorisation but cost .062 on anatomy ([stage 450](../stage450/NOTES.md)). Joining the region and local whole-brain models helped both families and left only a .012 lead on both scans ([stage 457](../stage457/NOTES.md)). These are weaker reasons to spend another training budget than the missing direct comparison.

## Why this hypothesis is plausible

A regional detail visible in T1 can help predict a T1-derived measurement even if FLAIR shows it poorly. A local match across the two types cannot reliably reward such detail. An independently moved version can reward it while reducing the usefulness of the original movement. A whole-brain match can still favour shared content. This is consistent with the distinction between common and modality-specific information in [FactorCL](https://proceedings.neurips.cc/paper_files/paper/2023/file/6818dcc65fdf3cbd4b05770fb957803e-Paper-Conference.pdf) and [DeCUR](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04236.pdf). Neither establishes an advantage for this particular scan pair. The proposal keeps one route through the final code. Stronger matching of a person's identity can still neglect useful factors, a risk studied in [Can contrastive learning avoid shortcut solutions?](https://proceedings.neurips.cc/paper_files/paper/2021/hash/27934a1f19d678a1377c257b9a780e80-Abstract.html).
