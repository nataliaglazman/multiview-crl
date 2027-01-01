# Where contrastive learning could gain an edge

30 December 2026 • Stage 461 • [ADNI](ADNI.md) · [AMIGO](EXTERNAL.md) · [Next experiment](NEXT.md) · [Reproduction](REPRODUCE.md)

**Keep the whole-brain match between T1 and FLAIR. For each local match, try a second independently moved copy of the same scan. Give the autoencoder exactly that second copy too.** This is the most informative change to test for the existing networks. The gain at 2 mm appears both in ADNI and in the four other studies grouped as AMIGO. The autoencoder still needs the same second copy for a fair test of the whole-brain objective.

The two scan types have different contrast. A **local match** asks the final code to identify the correct person's features in one small box among the people in the batch. Every box is queried through the same code. The **autoencoder with local matches** also learns contrastively. The practical question is whether matching the whole brain across scans adds anything over reconstruction or over local matching alone.

## The strongest result

The contrastive network with within-scan local matches had the best external score of all eleven models tested. R² is the share of variation predicted. The reader that turns codes into anatomical measurements was refitted for the external studies. No external people were used to train the encoders.

| Both scans at 2 mm | Contrastive, local across scans | Contrastive, local within scan | Local autoencoder | Within-scan lead over autoencoder [95% interval] |
|---|---:|---:|---:|---:|
| ADNI, 272 held-out people | .3109 | **.3210** | .3014 | +.0196 [.0119, .0274] |
| AMIGO, 1,354 people | .3912 | **.4211** | .3973 | +.0238 [.0205, .0271] |

The change in the contrastive network itself matters most. The gain from replacing cross-scan local targets is larger for T1 than FLAIR in both datasets. On AMIGO it improves 141 of 146 volumes, and the resulting model beats the local autoencoder in all four studies. The 1 mm model still uses cross-scan local targets and scores .4016 against .4041 for its local autoencoder. This is a reason to test within-scan targets at 1 mm. It does not establish that lower resolution is better.

![The local target change at fixed resolution](transfer.png)

The [new AMIGO contrasts](EXTERNAL.md) use the checked [stage 460 results](../stage460/RESULTS.md) that arrived during this analysis. The prediction about T1 was [recorded](FOLLOWUP.md) before those results arrived. The volume counts were added afterwards. The two datasets have different targets and the absolute scores cannot be compared directly.

## What changed the diagnosis

The main ADNI comparison uses both scans, the same number of training people, and one code per scan for all 253 anatomical measures. The project's useful difference is .015. An **own part** on ADNI is what remains of a measure after removing five common patterns. The simulated own parts below are known independent inputs.

![ADNI paired differences over the same 272 people](adni.png)

- **The autoencoder catches up on T1.** At 1 mm, adding the local tasks raises T1 prediction by .0810 for reconstruction and .0469 for contrastive. This shrinks the contrastive lead by .0340 on T1 and .0136 on FLAIR. The difference between those changes is .0204 [.0035, .0377]. At 2 mm it is .0242 [.0038, .0460]. These are differences within paired resamples.
- **At 2 mm, changing only where the contrastive local targets come from helps.** Moving from the other scan type to an independently moved copy of the same scan raises whole-measure R² by .0102 [.0012, .0183]. On the 253 own parts it raises R² by .0113 [.0075, .0150]. T1 alone accounts for almost all of the latter gain. The gain on the faintest 64 is uncertain.
- **How much of a lead is left?** Against the existing local autoencoder the within-scan model leads by .0196 [.0119, .0274] on whole measures, .0134 [.0090, .0183] on own parts and .0089 [.0016, .0162] on the faintest 64. The latter two miss .015. The autoencoder used the same movement for input and answer. The contrastive model used different movements. The remaining bias in simulated treatment studies differs by only .0043 [−.0019, .0101] under the gentler adjustment.
- **The existing 1 mm comparison uses local targets across scan types.** The lead with both scans is .0106 [.0031, .0182]. With FLAIR alone it is .0262 [.0153, .0372]. A single-scan advantage is useful when only that scan is available. It cannot establish that the combination holds more independent anatomy.

The [full analysis](ADNI.md) separates single-scan and paired contributions, checks bias under both adjustments and follows each measure across resolutions. This is an exploratory reanalysis of repeatedly used people. The intervals account for the saved resamples and three copies. They do not account for the sequence of questions asked over this split.

## Why turning the local loss down is a poor first bet

The local gradient is the direction and strength of the change the local task asks for at the final code. Its norm is about **13 times** the whole-brain gradient in the cross-scan networks at both resolutions. At exactly that ratio, even the largest possible angle between the local gradient and the sum of both gradients is arcsin(1/13), or 4.4 degrees. This follows by drawing the unit global gradient from the tip of a length-13 local gradient. This bound applies to a single update at that ratio, before the gradient travels back through the network. The reported ADNI ratio is an average and cannot bound every update.

I tested whether increasing the global task's relative influence would help. I trained **36 small networks** on the [existing simulated brains](../stage302/NOTES.md). There were three seeds, 2,000 training people and 1,000 test people. Each scan was reduced to 64 boxes with eight features each. All networks had the same input corruptions, 64 output numbers per scan and 1,500 updates. The local target and the whole-brain objective varied independently. The ratio was enforced directly at the code. The same [nonlinear reader](../stage413/wide413.py) scored every arm. [Rules](RULES.md) · [Settings](SETTINGS.md)

![Paired recovery for the two objectives and local tasks](simulation.png)

| Local task | Local / global gradient | Contrastive R² | Reconstruction R² | Local alone |
|---|---:|---:|---:|---:|
| None | 0 | .5929 | .5880 | — |
| Within each scan | 1 | .6083 | .5979 | .6143 |
| Within each scan | 13 | .6145 | .6098 | .6143 |
| Across scan types | 1 | .6057 | .6058 | .6185 |
| Across scan types | 13 | .6160 | .6187 | .6185 |

**The proposed equal-gradient model failed.** It scored below all five preselected comparisons in every seed. Lowering the ratio within scan widened the apparent lead over the matching reconstruction arm from .0047 to .0104 while reducing contrastive performance by .0062. Reconstruction fell more. That would make a worse model look more competitive.

**The local task explains much of the similarity in this simulation.** I compared which pairs of test people looked similar to each network, using a normalised correlation of the two similarity matrices with self-pairs excluded (debiased linear centred kernel alignment). Averaged over both scans and different initialisations, contrastive versus reconstruction scored .50 without local matching, .74 at equal strength and .96 at 13 times. At 13 times, contrastive and local-only networks also scored .96. The local-only control scored within .003 of the contrastive model in either local task. This result makes local-only training an important real-data control. It does not measure agreement between the real networks. [Geometry](geometry.csv) · [All scores](scores.csv)

**Limits.** The measured scores cover all eight independent inputs. The small spot was already unreadable in the reduced features (.001). The larger lesion's independent size signal scored .470 in those features but at most .013 on average in the neural codes. The input features have over six times as many varying numbers as the learned code. The other six signals carry almost all the neural score. These compact networks use feature dropout and noise, random batches, learned box maps and linear reconstruction. They cannot settle how the full 3D networks will respond. The true-input control scored .99999 and shuffled people −.0040.

## What the simpler controls found

In a [follow-up after the first simulation scores](LINEAR.md), I used the same 64 numbers per scan to test whether a simpler compression preserved the larger lesion's independent variation. Plain principal components scored .100 on that input. Predicting the other scan in each box before compression raised this to .250. Shuffling the training pairs before fitting the prediction gave .368. None reached .40. Across all eight inputs, the corresponding means were .601, .625 and .628. The shuffled result rules out claiming a pairing benefit from this comparison. One shuffle cannot establish which method is generally better. [All five linear controls](linear.csv)

## Decision

I would spend the next training budget on **matching the local augmentation across models**. At 2 mm, add the independently moved second copy to reconstruction and run local-only matching with the same copy. If global contrastive still adds useful anatomy, move the design to 1 mm. If the new autoencoder closes the gap, keep the practical improvement and attribute it to the training recipe. The [experiment plan](NEXT.md) specifies what to hold fixed, which result counts and why a separate bias test matters.
