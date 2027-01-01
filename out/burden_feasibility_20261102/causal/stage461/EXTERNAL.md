# Does the within-scan gain extend to other studies?

The ADNI analysis led to a specific [prediction](FOLLOWUP.md) before stage 460's group scores arrived on this PC. Switching the 2 mm contrastive network from cross-scan to within-scan local targets should improve T1 more than FLAIR, and improve the two-scan score. I used only the completed [stage 460 reports](../stage460/back/rule.txt) and saved group resamples. Both independent recounts agreed. This check extends that study's three predeclared comparisons.

The encoders were trained on ADNI and frozen. The reader was fitted by cross-validation within the external set of 1,354 people, stratified by study, and scored on 146 anatomical volumes. This tests transfer of the representation. It does not test transferring a predictor fitted on ADNI without refitting. The targets and evaluation differ from ADNI, so compare gaps within each study.

| Contrastive minus autoencoder | T1 | FLAIR | Both [95% interval] |
|---|---:|---:|---:|
| 1 mm, across-scan local | −.0097 | +.0255 | −.0025 [−.0070, .0017] |
| 2 mm, across-scan local | −.0081 | +.0060 | −.0061 [−.0099, −.0025] |
| 2 mm, within-scan local | +.0240 | +.0234 | +.0238 [.0205, .0271] |
| 2 mm, tuned without local matches | +.0710 | +.0515 | +.0547 [.0495, .0600] |

**The prediction held.** The 2 mm within-scan contrastive model scores .4211 with both scans, against .3912 for the cross-scan contrastive model. The paired gain is .0299 [.0271, .0328]. T1 gains .0321 [.0280, .0364], FLAIR .0174 [.0142, .0209]. The difference is .0147 [.0089, .0205]. FLAIR adds essentially the same amount beyond T1 in the two recipes, a difference of −.0022 [−.0055, .0011]. [New contrasts](external.csv)

**The strongest contrastive score and the largest gap come from different settings.** The tuned whole-brain contrastive model scored .3733, versus .3186 for the tuned autoencoder. That lead is large because the comparator also scores much lower. At 2 mm, the within-scan model beats the local autoencoder (.3973) in each of the three runs and in each study. The comparison still differs in the independent movement used for the local answer. The 1 mm local autoencoder scored .4041, versus .4016 for its contrastive counterpart.

| Study | People | 2 mm within-scan lead | Lead with reader fitted on the other three studies |
|---|---:|---:|---:|
| SABRE | 708 | +.0255 | +.0302 |
| EPAD | 351 | +.0181 | +.0078 |
| PREVENT-AD | 230 | +.0272 | +.0269 |
| POPPY | 65 | +.0305 | +.0272 |

The four ordinary within-study intervals exclude zero. With the reader fitted on the other studies, EPAD's interval includes zero [−.0034, .0172]. Three seeds give limited evidence about training variability. The volume labels likely come from T1 and there are no cortical thickness or area scores here.

**Bias** in the treatment simulations is also lower for the 2 mm within-scan contrastive model, by .0084 [.0062, .0109] with the gentler adjustment and .0182 [.0166, .0198] with the usual one. With the gentler adjustment it still leaves .3314 out of .6563 unadjusted. At 1 mm the difference is −.0017 [−.0049, .0015]. [Group bias report](../stage460/back/bias.txt)

[Stage 460 methods](../stage460/NOTES.md) · [Independent recount](../stage460/back/recount.log) · [Bias recount](../stage460/back/recount_bias.log)

## How broad is the gain?

After seeing the means I matched the [146 rounded volume scores](../stage460/back/measures.csv) and used the same group draws across resolutions. The within-scan 2 mm model improved 141 of 146 volumes over cross-scan local matching, 130 over the 2 mm local autoencoder and 134 over the 1 mm local autoencoder. Its margin over the latter is +.0170 [.0139, .0202], with three positive pairs. The numbers of wins are descriptive counts of correlated volumes. The cross-resolution comparison changes several things at once. [Breadth check](BREADTH.md) · [Outputs](breadth.csv)
