# Stage 443: how large must the code be at 1 mm, with and without many small matches? (whole brain)

Claimed 29 Dec 2026, 17:22 GMT. Rules written before any training or reading of this stage; the time of freezing is in `frozen_at.txt`.
**Approved:** Natalia, 29 Dec 2026 17:14:38 GMT: "Can we try this with 1mm models as well", about stage 428's figure; and 17:22:45 GMT, on the card "Train which code sizes at 1 mm, up to four networks at once?": "64, 256 and 1,024 numbers". Beside it: "12 networks, about 77 GPU hours (at most 90) and one scoring job. Answer on the morning of 31 December. The plot then lacks only the small matches at 128 numbers." That covers, once: the 12 networks, a short rehearsal on a card, writing out codes of saved networks, one scoring job. Not covered: other sizes or seeds, a second try beyond the 90 hours, reading the inside of these networks, a second scoring, any autoencoder.

## Question

At 2 mm (stage 428, known before these rules) more room in the code helps only when the network must also answer 256 small T1-FLAIR matches: 1,024 numbers read .026 more than 256 with small matches, .001 more with one match. Is that also so at 1 mm?

**Known beforehand:** the 2 mm answer; at 1 mm with 512 numbers, small matches read .330, one match .269 (stage 421). Some 1 mm codes of 64 to 256 numbers were read before, at other steps and with other questions (stages 313 and 315); no 1 mm code of 1,024 numbers exists, and none of small matches at another size than 512. So this asks whether a known result holds at the finer scale; it is not a blind test of it.

## The networks

Contrastive, whole brain, 1 mm, seeds 42, 1, 2, 20,000 steps, trained by the unchanged programs of stage 276 (**one match**) and stage 421 (**small matches** at weight 4 beside it). Only the size of the code changes.

Twelve new networks: small matches with 64, 256 and 1,024 numbers a scan, and one match with 1,024.

Used as they are: 512 numbers of both kinds (stages 421 and 276), one match at 64, 128 and 256 (stage 313's networks), the plain autoencoder at 64, 128, 256 (stage 315's) and 512 (stage 344's). All are read at step 20,000. Stages 313 and 315 kept most codes at other steps, so all 18 are written out again from the saved networks; the four that exist at step 20,000 must come back.

Both kinds were moved by up to 3 mm at random and turned by up to 3 degrees, so they differ in the small matches only. (At 2 mm the moves were 3 mm too.)

Order: small matches with 1,024 and 256 numbers and one match with 1,024 first, then small matches with 64. All are read together, once.

Each new network also writes the averages of its 8 mm layer in the 256 boxes to the cluster. They are only kept; no reading of them is planned or approved here.

## The reading

As in stages 421 and 428: reading R2 of 253 FreeSurfer measures, four kinds counting alike, codes of both scans, the paper's reader, 982 people in five folds, scored on the 272 people that no network trained on; 95% interval over people and seeds, 1,000 draws.

**Rule 1** (stage 428's words and lines).
- **MORE ROOM HELPS ONCE THE TASK ASKS FOR MORE:** with small matches 1,024 numbers read at least .015 more than 256, interval above 0, all three copies; AND this gain is larger than the one-match network's gain from 256 to 1,024, interval of the difference above 0.
- **IT DOESN'T:** the whole interval of the small-match gain lies below .015.
- **CAN'T TELL** otherwise.

**Rule 2, at every size that has both kinds** (64, 256, 512, 1,024): small matches minus one match. **HELPS AT THIS SIZE** if at least .015 and the interval above 0; else "not shown at this size". At 512 this is stage 421's old result, shown again and not new.

One try: no other size, weight or step after seeing this. No comparison between 1 mm and 2 mm has a rule.

## Gates (if one fails, nothing is read)

- **First, a short rehearsal on a card:** gate P for small matches, seed 42; then 100 steps with small matches and 1,024 numbers must finish on a 32 GB card. No network starts before both pass.
- **P, once for each kind and seed:** the first 500 steps of the saved 512-number run come out again within .005 or 2%, held-out loss before training within .002.
- **M:** at the pace of these 500 steps the run fits the time left; the card has 32 GB.
- **T:** settings equal the 512-number partner's but for the size; 11 evaluations; finite. The two kinds of one size and seed start alike (held-out loss before training within .002).
- **E** (codes of saved networks): the four codes that exist at step 20,000 come back within .001 of a number's spread; the box averages are right on made-up maps, and stage 406's averages of one saved network come back within .001 of a number's spread.
- **R1** people, runs, sizes and steps as named; **R2** stage 421's nine readings (512 numbers) come out again within .0001; **R3** finite; **B1** the bias of the nine comes out again within .0005; **B3** every bias is from both scans.
- `recount443.py` counts the answers again without sharing code.

**Does a size train normally?** Each job says so: the held-out match gets better than before training; the training losses fall; the small matches are right in more than twice chance (.0625) at step 2,000; at least half as many people matched as with 512 numbers. If not, the project's assistant is told at once; nothing is changed or stopped because of it.

If a network fails, nothing is read until Natalia has decided.

## Described only, no word depends on it

Bias left (gentler and usual) and how many of 245 measures have it at least halved, at every size; the four kinds; hippocampus; lesion load; the 12 memory measures' own parts; each scan alone; the plain autoencoder at 64 to 512; how many of 550 searches miss the person's other scan (275 people, both ways) and the matching loss. The 1,024-number codes read once more after being cut to their 512 main patterns a scan, as in stage 428.

## Plain explanations, named before the results

1. **A reader can lose with more numbers than people:** 2,048 numbers for about 785 people in each fit. The cut codes speak to this.
2. **Training length:** all sizes get 20,000 steps; a larger code may still be learning, or learn by heart sooner. The curves are shown.
3. **The rule compares 256 with 1,024.** If all of the gain comes between 256 and 512, "more room helps" is true up to 512 only.
4. **Three copies.** An interval over three copies is too narrow, so the pairs are asked too.
5. The same 272 people have judged many stages, the 2 mm answer among them. An agreement between 1 mm and 2 mm is not two independent proofs.
6. 256 boxes with 8 numbers ask for 2,048 numbers in all; 64 numbers cannot hold them apart. That small codes gain less is expected and says nothing about the brain.
7. The autoencoders have no small matches here. A lead over them mixes the kind of learning with the small matches.

## Cost

Stage 421's networks took 22,985 to 23,125 s each. Each network stops for good at 26,700 s over all its starts (7.4 hours), the first job (rehearsal and saved codes) at 3,600 s: together at most 90 GPU hours. The watcher keeps the sum, sends at most four at a time, only after all of stage 438's and stage 430's networks have been sent, and never while another job of the project waits for a card.

The programs also know the sets of 9 and 15 networks that were on the card's other answers; they are not used.
