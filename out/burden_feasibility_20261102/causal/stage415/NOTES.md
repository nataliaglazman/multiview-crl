# Stage 415: one code that must answer many small matches (2 mm, whole brain)

Claimed 28 Dec 2026 19:18 GMT. Rules written 28 Dec 2026 19:26 GMT, frozen 19:56 GMT, before any training or reading of this stage.
**Approved:** Natalia, 28 Dec 2026 19:15:01 GMT, chose "Run the small test" on the card "Train three test networks that match T1 and FLAIR in many small places?". Beside it: "Three contrastive networks at 2 mm, up to 4 GPU hours, then one job without a GPU that compares their codes with the saved contrastive and autoencoder codes. Rules first." Not covered: 1 mm, other seeds or settings, reading other layers, a second try after a result.

## Question

At the 8 mm layer the contrastive networks lead the autoencoder by more than in their codes (stage 406). Does a code that has to answer many small matches keep more of that? Natalia's points (28 Dec): give the contrastive model an edge in the codes, and do it so that style is removed by the loss ("we dont actually remove style" of a squeeze after training), "smarter" than an extra layer.

## The one change

Stage 333's run S exactly (2 mm whole scans, 512 numbers a scan, seeds 42, 1, 2, look-alike batches of 32, T1 and FLAIR moved separately by up to 3 mm and 3 degrees, 20,000 steps), its usual T1-FLAIR match kept at weight 1, plus the small matches at total weight 4:

- **Places:** stage 212's 256 boxes, cut without labels.
- **Question:** one scan's code, standardised over the batch, through one linear map to 256 x 8 numbers.
- **Answers:** the other scan's 8 mm layer (after the second convolution, 32 channels) averaged in the box, through one linear map a box to 8 numbers.
- **Match:** in each box the question must pick the same person among the 32 of the batch: standardised over the batch, cosine, temperature .1, cross-entropy from question to answers. T1 asks FLAIR and FLAIR asks T1; the mean over boxes and the two ways. Chance is log 32 = 3.47.
- The gradient reaches both networks from both sides. The moved scans' features are those of the usual pass.
- The maps are used in training only, saved with the checkpoint, and are no part of the code. Same learning rate (.0001). Their gradient is limited by itself, so that with weight 0 the networks train bit for bit as in stage 333.

A box is fixed, so with separate moves it covers slightly different tissue in the two scans. On the project's assistant's made-up data (28 Dec) that did no harm; not tested on real scans.

## The reading

Everything as for the codes in stage 406: 253 FreeSurfer measures (volumes, area, cortical volume and thickness count alike), codes of both scans side by side, the paper's reader (ridge, then a Gaussian kernel), 982 people in five folds, scored on the 272 people no network trained on. The 95% interval draws people and the three seeds again, 1,000 times.

**All networks at step 20,000**, where all have trained equally long (as in stage 344). Compared with the saved codes of the same seeds: one match (stage 333, S) and the autoencoder (stage 344, Q).

**Rule.**

- **PASS** if both hold: (a) ahead of the autoencoder by at least .03, interval above 0, all three pairs ahead; (b) ahead of the usual one-match codes by at least .015, interval above 0.
- **DOES NOT PASS** if either lead is below its line.
- **CAN'T TELL** if both leads reach their lines but an interval or a pair does not agree.

After a PASS we would ask Natalia about 1 mm. One try: no other weight, box size or step is chosen after seeing this.

**Can the lines be told from chance?** At 1 mm, copies of one network differ in this reading by a standard deviation of .008 (contrastive, six seeds) and .005 (autoencoder). So the mean of three differences between contrastive copies moves by about .007 from training alone if seeds were unpaired: .015 is about two of those, and .03 against the autoencoder is far beyond chance. The spread at 2 mm on these 253 measures is not known. At 1 mm the usual contrastive codes lead the autoencoder's by .020 at step 20,000, so (a) also asks for more than today's lead.

## Gates (if one fails nothing is read)

- **P, in each training job:** weight 0 for 500 steps gives the losses of stage 333's own run of that seed within .005 or 2%, and the same held-out loss before training within .002.
- **T:** each run's settings equal its stage 333 partner's but for the small matches; 11 evaluations; finite; same start.
- **R1:** the people, their order and the measures are stage 406's; every code is of the named run and step, 512 numbers, finite.
- **R2:** a stage 406 code (1 mm, seed 42) read again gives stage 406's numbers within .0001. **B1:** its bias comes out within .0005.
- `recount415.py` counts the answer again without sharing code.

## Described only, no word depends on it

The same at stage 333's stopping steps (14,000, 12,000, 6,000; the autoencoder's codes at those steps are saved too); each scan read alone; kinds of measures; own parts; the bias left (stage 406's test, both scans); people matched; the small matches on validation people at every 2,000 steps. **Early warning:** if at step 2,000 validation people are picked right in less than twice chance (.0625) on average over boxes, the small matches are hardly learned and a weak result says little about the idea. Nothing is stopped or changed because of it.

**No style check.** "How well the other scan predicts the code" called a squeeze that keeps T1's own content as clean as one that does not (stage 412's made-up world), and no better one has been tested. So nothing here may be called "style removed" or "only content"; the loss favours what both scans show, no more.

## Plain explanations, named before the results

1. **More training signal, not places.** The small matches also train the early layers harder. This stage cannot tell the two apart.
2. **Memorising.** 256 matches on 1,121 people can be learned by heart; the gap between training and validation people shows it. The 272 scored people are new.
3. **The same 272 people** have judged many stages, and showed that the 8 mm layer leads.
4. At 2 mm the 8 mm layer comes one convolution earlier than at 1 mm, so "does not pass" here would not settle 1 mm.

## Cost

Three V100 jobs of about 50 minutes; each stops for good at 80 minutes over all its starts, so all stay within 4 GPU hours. Then one CPU job of about 40 minutes. The watcher sends the training jobs only when no training or checking job of the project's other threads is waiting for a graphics card.
