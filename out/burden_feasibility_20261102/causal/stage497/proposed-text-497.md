# Suggested wording from stage 497 (not put into the draft)

**One sentence beside the graph scores, or in the limitations after "FreeSurfer's measures are not the true factors" (line 191 of the short draft):**

> Six of the seven measures have no counterpart that was made from FLAIR, but one has: the volume of white matter lesions, which UC Davis measured mainly on the FLAIR scan. With it in place of FreeSurfer's T1 lesion measure, the network with the added objective again recovers a better graph than the usual contrastive network (F1 0.67 against 0.57 in 256 participants, difference 0.10, 95% interval 0.04 to 0.15).

**If a reviewer asks for both kinds of measures together:**

> With all seven FreeSurfer measures and the FLAIR lesion volume as eight nodes, the difference remains (F1 0.60 against 0.51, difference 0.09, 0.03 to 0.14). All graphs score lower than with one lesion measure, because the two lesion measures nearly coincide (correlation 0.86) and each can explain the other's links.

**Do not write**

- that the lesion volume is made from FLAIR alone: the method also uses the T1 scan;
- that the usual network loses the lesion link: it finds it as often as the new one (.87 against .89). What it loses is grey matter, entorhinal thickness and the frontal area.
