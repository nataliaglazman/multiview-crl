# Stage 332: are faint shared factors also missed outside our brain-scan simulator?

Rules written 24 Dec 2026, 08:35 GMT (desktop session 01d4ef5f), before any network of this stage was trained. This is experiment 4 of the paper
draft. The task came through the session that plans the paper's experiments, so there are no words of the user to quote yet.
**Only rules, scenes, tests and a timing so far. The training waits for the user's word.**

## In short

- Small drawn landscapes instead of brain scans. Each scene is drawn twice: once painted, once as an ink outline.
- Eight known factors. Two of them can be made fainter without touching anything else: the size of one disc (small, in one place) and the
  width of thin stripes (spread over the whole picture).
- **Question 1.** As each is made fainter, when does the code stop holding it, while a network trained with labels still finds it?
- **Question 2.** What does that cost a treatment-effect estimate, and does the cost rule give the size?
- **Question 3.** Does training on one quarter of the picture bring the factor back?

## Why

- Every loss that the paper counts comes from one brain-scan generator. A reviewer can say: that is your simulator, not contrastive learning.
- **The lesson of stage 326 (23 Dec).** The newer network learned faint sulcal width late; it did not lose it. Half the strength took four times
  the steps. Only a tiny faint spot stayed at zero. So this stage trains for long, reads the codes at many steps, and measures *when* a
  factor is learned and not only *whether*.

## Could the public benchmark do it? No (checked 23 Dec)

- Multimodal3DIdent (Daunhawer et al. 2023, used by Yao et al. 2024) is a set of finished pictures with a caption each.
- Picture and caption share only three factors: the object's shape, its left-right place and its height, with 7, 3 and 3 values. They are not linked
  to each other, so there is no own part to read and no factor that could stand in for a lost one.
- None of them can be made fainter without rendering every picture again (in Blender), and nothing in it is small and faint.
- So we draw our own scenes. They keep the benchmark's idea: a scene of objects, seen in two very different ways.

## Terms

- **Look:** one of the two ways a scene is drawn. *Painted:* filled shapes on light paper. *Ink:* outlines on dark paper.
- **Own part:** the part of a factor that no other factor causes.
- **Strength:** how strongly the disc or the stripes are drawn, relative to their full contrast. At × 0.1 they have a tenth of it.
- **Code:** the 11 numbers that a trained network gives for one picture.
- **Held:** the own part is read from the code with R² of at least .40, in both looks, on 1,000 scenes not used for training.
- **Random batches:** a scene is trained beside 31 others drawn at random. This is the usual way.
- **Similar batches:** beside the 31 scenes with the most similar codes (the brain study's usual way).
- **Label-trained twin:** the same networks, scenes, batches and steps, but trained with labels to give the eight own parts.

## The scenes

- 64 × 64 pixels, one grey channel.
- **Six clear factors:** height of the hill, height of the sun, size of the house, height of the tree, place of the cloud, place of the boat.
- **Two that can be dimmed:** the size of a disc in the sky, and the width of thin slanted stripes over the whole picture.
- **The causal graph:** hill → house → disc; sun → cloud → stripes; hill → tree ← sun; the boat stands alone. A child is .6 × its cause + .8 × its own
  part (the tree: .5 × each cause + .71 × its own part). Own parts are drawn evenly between two limits, so every object stays in the picture.
- **The disc and the stripes hang in the graph in the same way.** A difference between them then comes from how they look, not from their links.
- **Equal amounts.** At the same strength, the disc and the stripes change the picture by the same total amount when their factor moves by one
  standard deviation. One does it in a few pixels, the other in all of them.
- **Dimming changes nothing else.** The same scenes, looks and noise are drawn again with only that one contrast lowered.
- **Every picture has its own contrast, brightness and noise,** drawn separately for the two looks.
- **Endless scenes.** Every 500 steps the networks get 2,000 new scenes (as many as the brain study has people). No scene comes back. The theory
  assumes unlimited data, so here a lack of data cannot be the reason for a loss.

## Networks and training

- E's network in two dimensions: four stride-2 convolutions (16, 32, 64, 64 channels, GELU), flatten, one linear map to 11 units (eight factors, plus
  one, plus two spare). One network per look, both from the same starting weights. The scan alone, no extra term, as in stage 326.
- The recipe's loss and settings: InfoNCE on codes standardized per batch, cosine, temperature .1, negatives from the other look only, batches of 32,
  AdamW at 1e-4, gradient clipped at 2. Similar batches are rebuilt every 500 steps. No random shifts: every scene is new.
- **100,000 steps,** twice the longest brain run. The codes of the held-out scenes are kept at 21 steps between 0 and 100,000.

## Steps

**1. Pilot** (seeds 101–103). Contrastive networks at full strength only, both kinds of batches (6 runs), and one label-trained twin at each
   strength (9 runs).
   - All eight factors must be held in 3 of 3 runs with each kind of batches, and the twin must find both dimmed factors down to × 0.1 (R² of at least .60 in
     both looks). Otherwise the scenes are changed, the change is written here, and the pilot is repeated.
   - **No contrastive network sees a dimmed picture in the pilot.** So the scenes cannot be tuned towards the answer. After the pilot they are fixed.

**2. The test** (seeds 1–10). Nine sets of scenes: full strength; the disc at × 0.4, × 0.2, × 0.1 and × 0.05; the stripes at the same four. Two kinds of
   batches. 180 runs, and 27 label-trained twins (three a set).

**3. One quarter of the picture** (seeds 1–10). The picture is cut into four equal quarters. The networks see only the one that holds the disc; the
   rest is blank. For each dimmed factor, at the highest strength at which it is missed: both kinds of batches, so at most 40 runs, and 6 twins.

**4. The estimate.** No training: stage 303's treatment studies with the codes of step 2.

## Rules

**Reading.** Codes are read with stage 326's reader at 50,000 and at 100,000 steps. For each setting, the length at which more codes hold the factor counts;
a tie goes to 100,000. (As in stage 326; it favours the contrastive networks.)

**Rule 1. One factor, one strength, one kind of batches (ten codes).**
- **Held:** at least 8 of 10 hold it. **In part:** 3 to 7.
- **Missed:** at most 2 of 10 hold it, and it is not climbing.
- **Still climbing:** fewer than 8 hold it, and the median read at 100,000 steps is at least .05 above the one at 80,000. Then all ten runs go on to 200,000
  steps, once, and are read again (climbing is then counted from 160,000).
- **No word** if the label-trained twins do not find it (their median below .60 in either look).
- "Missed" means *not learned by then*. It never means *never*. Rule 5 is about that.

**Rule 2. The answer for each dimmed factor.** Random batches decide, because they are the usual way.
- **Missed outside our simulator:** with random batches it is held at full strength and missed at some lower strength.
- **Missed even with similar batches:** the same is also true with them.
- **Not shown:** anything else.

**Rule 3. The cost.** Stage 303's rules, with the dimmed factor in place of sulcal width. *Missing* codes: the runs at the highest strength at which it is
missed, of each kind of batches that misses it. *Holding* codes: the same seeds at full strength. Each look alone.
- **It costs:** the missing codes leave at least .02 more bias than the holding ones because of this factor, with the 95% interval above 0.
- **By the amount the rule says:** the bias that goes away when the factor's true value is supplied, minus price × unread share, has its whole 95%
  interval inside ±.02.
- **The factor explains it:** with its true value supplied, the two kinds of codes differ by less than .02 (whole interval).
- All three: **the cost rule holds here too.** Otherwise each part gets its own word, as in stage 303.

**Rule 4. The quarter,** for a missed factor. *Brought back:* at least 8 of 10 hold it with either kind of batches. *Not brought back:* at most 2 with both, and
not climbing. *In some runs:* anything between. *No word* if the quarter's label-trained twins do not find it (below .60).

**Rule 5. Late or lost?** The time of a factor is the step at which the median read of its ten codes first passes .40. Stage 326 found that half the
strength takes four times the steps (time goes with one over strength squared).
- **The same law here:** over the strengths that have a time of 1,000 steps or more (at least three are needed), the slope of log time against log
  strength is between −2.5 and −1.5, with its whole 95% interval (seeds redrawn).
- If so, the law gives the step at which each missed factor would be learned, and the paper says "late" with that number, not "lost".

## What the answers would mean

| the disc | the stripes | what the paper can say |
|---|---|---|
| missed | missed | Contrastive learning also misses faint shared factors in pictures that are not brain scans, whether small or spread out. The claim is general. |
| missed | not shown | It also misses a small faint factor there. A faint one spread over the picture is learned. The claim is about small ones. |
| not shown | missed | It also misses a faint factor spread over the picture. The small one is learned. |
| not shown | not shown | The loss is not shown outside our simulator. The paper says so, and goes to MICCAI. |

- If similar batches hold a factor that random ones miss, the sentence adds: "with the usual random batches; batches of similar scenes keep it".
- If rule 5 finds the law, "misses" becomes "learns too late: half the strength takes four times the training".

## Gates (if one fails, what it covers is not read)

- **Scenes.** The tests pass on the machine that trains, and the held-out scenes have the same checksums there.
- **Full strength.** With a kind of batches, each of the eight factors is held in at least 8 of 10 runs.
- **Training worked.** The right arguments, all steps, and a loss at the end of at most .60 of its value at step 50, in every run.
- **Untrained networks** read below .40 for the disc and the stripes at every dimmed strength.
- **The reader** gives the numbers of stage 326's reader again on codes that it has read.
- **The estimate.** With all eight true factors the bias is within ±.03. Leaving the dimmed factor out adds .02 or more when it drives treatment and
  outcome, and stays within ±.02 when it does not.

## Described, no verdict

- The other seven factors in every setting, and how each reads as training goes on.
- When the label-trained twins find each factor, beside the contrastive networks.
- Every code of the test as one dot: the bias that goes away with the true factor against price × unread share.
- The quarter's code beside the whole picture's code: how many of the eight factors they hold together, and the bias.

## Chance

- If the strength made no difference, a factor would be called held at full strength and missed at a lower one in at most 1.1% of cases, whatever its rate.
- A true rate of 10% is called missed in 93% of cases, 20% in 68%, 30% in 38%. A true rate of 90% is called held in 93%.

## Plain explanations to keep in view

- **The pictures do not show it:** the label-trained twin.
- **The network cannot learn it, or needs longer:** the same twin, with the same steps.
- **Too little data:** ruled out by the endless scenes.
- **Too few units:** two spare units, as on the brain scans. Wider codes are not tested here.
- **It is only late:** rule 5, and the reads at 21 steps.

## Expectation (mine, before any result; low confidence)

- The scenes pass the pilot at the first try: 60%.
- With random batches the disc is missed at some strength: 80%, the stripes: 75%, both: 70%. With similar batches: the disc 65%, the stripes 55%.
- The law of stage 326 holds: 60%. **A guess to test beside it:** the contrastive loss must find a factor in both looks, so faintness counts twice (time
  goes with one over strength squared). Labels are not faint, so for the twin it counts once (one over strength).
- The cost rule holds: 85%. The quarter brings the disc back: 85%, the stripes: 50%.

## What this stage does not cover

- Photographs or other real pictures. One drawing program, one small network, batches of 32, one loss, codes of 11 units.
- Regions chosen without knowing where the disc is (stage 326 tests that on brain scans). Here only one quarter is trained.
