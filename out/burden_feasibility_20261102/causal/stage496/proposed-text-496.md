# Suggested wording from stage 496 (not put into the draft)

**For the limitations, in place of "A public contrastive encoder trained on 114,000 head scans reaches a mean R2 of 0.41, with many more dimensions" (line 191 of the short draft), or as a short paragraph of its own:**

> The omission is not a matter of small encoders alone. We trained contrastive T1-FLAIR heads (512 numbers) on the frozen features of a public encoder that had seen 114,000 head scans (Wald et al., 2025). The heads matched 99% of held-back pairs, yet explained less of the 253 brain measures than the encoder's own features cut to the same size (mean R² 0.337 against 0.366, difference 0.030, 95% interval 0.018 to 0.041). When the head was also asked for the numbers on which the two scans agree, the loss was gone (0.363, 0.026 above the plain head, 0.018 to 0.033) while the scans agreed at least as well (0.62 against 0.59). The gain appears from the FLAIR scan alone as well (0.023, 0.014 to 0.032), although all measures were computed from T1, so it is content that both scans share. The causal graphs did not differ between the two heads (difference in F1 -0.01, -0.04 to 0.02).

**For the passage on the new objective or on the trade-off, in place of stage 495's stand-in numbers:**

> A trained network is not needed for this. Numbers computed from fixed random filters, chosen by the T1-FLAIR pairs alone, gave the same graphs as the network at the same agreement between the scans (F1 0.66 and 0.66 at an agreement of 0.51, 0.63 and 0.64 at 0.64; differences -0.006 [-0.035, 0.023] and 0.008 [-0.019, 0.036]) and explained the brain measures equally well.

**If a reviewer asks about scan resolution:**

> The formula's graphs were the same from 1 mm scans and from the same scans averaged to 2 mm (F1 0.64 both, difference -0.002 [-0.039, 0.035]).

**Do not write**

- that the recipe improves graphs on the public model: not shown;
- that a trained network is needed, or that it does better than the formula;
- that this answers the question about image-text models: it is one public encoder of head scans with small heads on frozen features;
- that appearance or style is removed.
