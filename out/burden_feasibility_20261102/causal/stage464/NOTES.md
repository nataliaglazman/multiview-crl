# Stage 464: at 1 mm, contrastive against autoencoder with the SAME kind of small matches

Rules by the project's assistant, 30 Dec 2026, 06:53 GMT, written down before any code, training or reading of this stage; its words stand in quotes, what was made exact stands below them. Natalia's own yes (30 Dec 06:52:31 GMT, "Both tests") is in `approved.txt`.

## Why

With small matches in both, contrastive leads by .024 at 2 mm on the AMIGO people, and is level at 1 mm (stage 460). But the 1 mm pair differs in more than the main loss: contrastive's small matches are answered by the OTHER scan (stage 421), the autoencoder's by its own unmoved scan (stage 427). Here both are answered in the same way.

## The three networks

> Stage 421's trainer and settings with one change: the small matches are answered by the code's OWN scan, taken from the UNMOVED scan, exactly as in stage 427's autoencoder ("own scan, unmoved"). The T1-FLAIR match of the whole code stays at weight 1, the small matches at weight 4. Seeds 42, 1, 2; 20,000 steps; 512 numbers.

Exact: the moved scans give the codes, as before; the same people's unmoved pictures of the same scan type go once more through the first three convolutions, gradient on, and answer (`local427.py`'s own function, imported). The mean over the two scan types, times 4. Boxes, heads, their start, temperature, batches, moves and optimiser are stage 421's. The moves' random stream is not touched, so the usual part of a run is stage 276's. One difference to the autoencoder stays: its weight is steered to hold stage 421's share of the gradient, contrastive's is fixed at 4, the weight at which that share was measured.

If the second pass doesn't fit the card's memory, its middle results may be computed again in the backward pass instead of being kept (`torch.utils.checkpoint`). That changes no number; the test shows it.

## Gates in each training job

> Gate P as in stage 421 (weight 0 for 500 steps gives the partner's losses), T, and M: at the pace of these steps the run must fit into 48,000 s over all its starts (three networks: at most 40 GPU hours) and into a 32 GB card.

- **P:** weight 0 for 500 steps, the small matches computed all the same: stage 276's own losses at every 50 steps within .005 or 2%, the held-out loss before training within .002.
- **M:** seconds a step from those steps; if 20,000 of them and 900 s more don't fit the time left, nothing is trained.
- **T:** settings equal stage 276's but for the small matches; 11 evaluations; finite; same start.

A gate that fails is no crash: nothing is changed or sent again without the project's word.

## Reading

> Partner: stage 427's saved autoencoder. Reading on ADNI: stage 427's, on AMIGO: stage 460's. Contrastive minus autoencoder, both scans, with stage 460's words (line .015) on each. Together: "contrastive leads at 1 mm too, with the same kind of small matches in both" only if AMIGO says LEAD and ADNI LEAD or SMALL LEAD; "a small lead at 1 mm" if both say LEAD or SMALL LEAD but AMIGO not LEAD; otherwise "no lead shown at 1 mm".

> Second question on AMIGO: new networks minus stage 421's; "it matters which scan answers" at .015 or more, interval above 0, all three copies. On ADNI described.

Exact: AMIGO: letters g (new), b (427), n (421), copies 42, 1, 2, the programs of stage 463 (stage 460's with a list), all of stage 460's checks; b and n must come back within .001 of stage 460's readings; exchanged people with g, b and n, copy 42. ADNI: 253 FreeSurfer measures, four kinds counting alike, the paper's reader, 982 people in five folds, scored on the 272 people no network trained on, 1,000 draws over people and copies; gates R1 to R3 and B1 of stage 427, whose readings of its own networks must come back within .0001. Three pairs of the same seed. Both answers are reported whatever they are.

## Described only

> Described: bias, each scan, studies, structures, lesion load on ADNI, how often a small match is right.

## Known before

- AMIGO (stage 460): n .402, b .404, difference -.003 [-.007, .002]. ADNI (stage 427): .330 against .319, +.011 [.003, .018].
- At 2 mm own-scan answers from a second look helped contrastive: ADNI +.010, AMIGO +.030 over T1-FLAIR answers (.421, .391). That was a moved second look; here the answer is unmoved, as in the 1 mm autoencoder. So this is not the 2 mm set-up repeated.
- The same 272 ADNI people and 1,354 AMIGO people have judged many stages. Being ahead here would be the third 1 mm comparison tried.

## Limits

- One try: no other weight, look, seed or step after seeing this.
- The autoencoder's share was measured in stage 421's networks, whose answers came from the other scan; the new contrastive networks' own share is written down (described).
- Three copies; volumes only on AMIGO; both networks learn training people by heart.
- Stage 462 (another thread) tests at 2 mm, and perhaps later at 1 mm, small matches from an independently moved look in both. That is another set-up; neither replaces the other.

## Jobs and order

> Three at a time, only after all of stage 443's networks have ended; stage 443 keeps its place, and the watcher waits while another job of the project waits for a card.

Three trainings (48,000 s each at most, over all starts), then one ADNI scoring job without a card, one AMIGO export (at most 3,600 s), one AMIGO scoring job without a card. Repeats after a crash are covered; a restart goes on from the last save.
