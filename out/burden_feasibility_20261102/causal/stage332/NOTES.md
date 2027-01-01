# Stage 332: are faint shared factors also missed outside our brain-scan simulator?

Rules written 24 Dec 2026, 08:35 GMT (desktop session 01d4ef5f), before any network of this stage was trained. This is experiment 4 of the paper
draft. The task came through the session that plans the paper's experiments, so there are no words of the user to quote yet.
**Only rules, scenes, tests and short trial runs so far. The training waits for the user's word.**

**The rules were changed on 24 Dec, 16:51 GMT, before any pilot or test run** (the first version is `rules_v0.md`). Short trial runs had shown that the
first scenes could not answer the question. What changed and why is under "Changed after the trial runs". These notes are the current version.
**One addition on 25 Dec, 11:20 GMT, still before any pilot or test run:** the step at which rule 3 takes the codes (its first bullet), and why.

## In short

- Small drawn landscapes instead of brain scans. Each scene is drawn twice: once painted, once as an ink outline.
- Eight known factors. Two of them can be made fainter without touching anything else: the size of one disc (small, in one place) and the
  width of thin stripes (spread over the whole picture).
- **Question 1.** As each is made fainter, when does the code stop holding it, while a network trained with labels still finds it?
- **Question 2.** What does that cost a treatment-effect estimate, and does the cost rule give the size?
- **Question 3.** Does training on one quarter of the picture bring the factor back?

## Changed after the trial runs (24 Dec, before any pilot or test run)

Short runs on processors only, seeds 901–903. **Every contrastive one was at full strength,** so nobody has seen what contrastive learning does with a dimmed picture.

**1. The two looks now differ by small errors. Without them the network dropped even clear factors.**

| own part, R², lower look | steps | the six clear factors | disc | stripes |
|---|---|---|---|---|
| looks agree exactly, random batches | 10,000 | .23 to .57 | .52 | .70 |
| looks agree exactly, similar batches | 10,000 | .16 to .29 | .63 | .74 |
| small errors (SD .3), random batches | 4,000 | .75 to .90 | .81 | .82 |
| small errors (SD .3), similar batches | 4,000 | .72 to .91 | .80 | .82 |

- These four runs had noise of SD .02. With the final scenes (SD .005) all eight factors are held from step 100 on, with both kinds of batches (one run each, 1,000 steps; .73 to .90 at the end).
- An untrained network reads the hill at .58 to .78, so training made the clear factors worse. With 9,000 scenes to learn the reading from instead of 800, most of them
  were still at .29 to .53 (the boat .67 with random batches). So most of the loss is real; a part is a code too bent for the reader.
- **Likely reason:** when the looks agree exactly, two or three finely drawn factors are enough to tell a scene from 31 others, and nothing makes the network learn the rest. That
  easy features keep others out is known (Chen et al. 2021, Robinson et al. 2021; read for stage 335).
- **Worth keeping in mind for the paper (one run of each kind, no rule):** faintness is not the only way to lose a factor. A clear one is lost when the others already
  tell the samples apart.

**2. Fainter strengths:** × 0.2, 0.1, 0.05 and 0.02 instead of × 0.4, 0.2, 0.1 and 0.05.
- At full strength both faint factors are learned within 100 steps (six runs), about twenty times sooner than sulcal width in the brain. If half the strength takes four times the
  steps, as in stage 326, × 0.05 is learned at about step 10,000 to 40,000 and × 0.02 at about step 60,000 to 250,000. The first strengths would have shown no loss.
- The noise is lower for the same reason (SD .005 instead of .02): the pictures must still show the factor at × 0.02.

**3. 50,000 steps instead of 100,000,** as in stage 326. **New step 4:** some runs go on to 300,000 steps, to see whether a missed factor is late or lost.

**4. The label-trained twin** follows the factors with a loss that ignores the size of the codes. The first version had to grow its outputs first, and was ten times slower than the
contrastive networks even at full strength: an unfair comparison. The new one (one run a strength, 4,000 steps) passes R² .40 in both looks between these steps:

| strength | full | × 0.2 | × 0.1 | × 0.05 | × 0.02 |
|---|---|---|---|---|---|
| disc | 0 and 50 | 200 and 300 | 500 and 750 | 1,000 and 1,500 | not by 4,000 (painted: 1,000 and 1,500) |
| stripes | 0 and 50 | 100 and 150 | 300 and 500 | 750 and 1,000 | 3,000 and 4,000 |

So labels find both factors at × 0.05 well within 4,000 steps, and very likely at × 0.02 within 50,000; the pilot checks it. Half the strength costs the twin 2 to 3 times the steps.

## Why

- Every loss that the paper counts comes from one brain-scan generator. A reviewer can say: that is your simulator, not contrastive learning.
- **The lesson of stage 326 (23 Dec).** The newer network learned faint sulcal width late; it did not lose it. Half the strength took four times
  the steps. Only a tiny faint spot stayed at zero. So this stage reads the codes at many steps, measures *when* a factor is learned and not only
  *whether*, and lets some runs go on much longer.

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
- **Small errors:** each look draws every factor slightly wrong, independently of the other look (SD .3 of the factor's own). The two looks then
  correlate .92 on a factor. Nobody can read an own part better than about .85 (.92 for the hill, the sun and the boat).
- **Code:** the 11 numbers that a trained network gives for one picture.
- **Held:** the own part is read from the code with R² of at least .40, in both looks, on 1,000 scenes not used for training.
- **Random batches:** a scene is trained beside 31 others drawn at random. This is the usual way.
- **Similar batches:** beside the 31 scenes with the most similar codes (the brain study's usual way).
- **Label-trained twin:** the same networks, scenes and steps with random batches, but trained with labels: eight units, each trained to follow one
  factor. Its loss ignores the size of the codes, as the contrastive loss does. Its codes are read like all others.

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
- **The two looks agree only up to small errors,** as two scans of one person do.
- **Endless scenes.** Every 500 steps the networks get 2,000 new scenes (as many as the brain study has people). No scene comes back. The theory
  assumes unlimited data, so here a lack of data cannot be the reason for a loss.

## Networks and training

- E's network in two dimensions: four stride-2 convolutions (16, 32, 64, 64 channels, GELU), flatten, one linear map to 11 units (eight factors, plus
  one, plus two spare). One network per look, both from the same starting weights. The scan alone, no extra term, as in stage 326.
- The recipe's loss and settings: InfoNCE on codes standardized per batch, cosine, temperature .1, negatives from the other look only, batches of 32,
  AdamW at 1e-4, gradient clipped at 2. Similar batches are rebuilt every 500 steps. No random shifts: every scene is new.
- **50,000 steps,** as in stage 326. The codes of the held-out scenes are kept at 22 steps between 0 and 50,000.

## Steps

**1. Pilot** (seeds 101–103). Contrastive networks at full strength only, both kinds of batches (6 runs), and one label-trained twin at each
   strength (9 runs).
   - All eight factors must be held in 3 of 3 runs with each kind of batches, and the twin must find both dimmed factors down to × 0.02 (R² of at least .60 in
     both looks). Otherwise the scenes are changed, the change is written here, and the pilot is repeated.
   - **No contrastive network sees a dimmed picture in the pilot.** So the scenes cannot be tuned towards the answer. After the pilot they are fixed.

**2. The test** (seeds 1–10). Nine sets of scenes: full strength; the disc at × 0.2, × 0.1, × 0.05 and × 0.02; the stripes at the same four. Two kinds of
   batches. 180 runs, and 27 label-trained twins (three a set).

**3. One quarter of the picture** (seeds 1–10). The picture is cut into four equal quarters. The networks see only the one that holds the disc; the
   rest is blank. For each dimmed factor, at the highest strength at which it is missed: both kinds of batches, so at most 40 runs, and 6 twins.

**4. Late or lost?** For each factor, five of the runs that miss it (seeds 1–5, random batches, the highest strength at which it is missed) go on to 300,000
   steps. 10 runs.

**5. The estimate.** No training: stage 303's treatment studies with the codes of step 2.

## Rules

**Reading.** Codes are read with `read332.py`: stage 326's reader without its mixtures of two kernels, which were made for codes in blocks. For each setting, the
reads at 20,000 and at 50,000 steps are compared, and the length at which more codes hold the factor counts; a tie goes to 50,000. (As in stage 326; it favours the
contrastive networks.)

**Rule 1. One factor, one strength, one kind of batches (ten codes).**
- **Held:** at least 8 of 10 hold it. **In part:** 3 to 7.
- **Missed:** at most 2 of 10 hold it, and it is not climbing.
- **Still climbing:** fewer than 8 hold it, and the median read at 50,000 steps is at least .05 above the one at 40,000. Then all ten runs go on to 100,000
  steps, once, and are read again (climbing is then counted from 80,000).
- **No word** if the label-trained twins do not find it (their median below .60 in either look). If plain ridge regression on the pixels does find it there,
  the notes say: "the same network misses it with labels too, so the miss is not special to contrastive learning".
- "Missed" means *not learned by then*. It never means *never*. Rule 5 is about that.

**Rule 2. The answer for each dimmed factor.** Random batches decide, because they are the usual way.
- **Missed outside our simulator:** with random batches it is held at full strength and missed at some lower strength.
- **Missed even with similar batches:** the same is also true with them.
- **Not shown:** anything else.

**Rule 3. The cost.** Stage 303's rules, with the dimmed factor in place of sulcal width. *Missing* codes: the runs at the highest strength at which it is
missed, of each kind of batches that misses it. *Holding* codes: the same seeds at full strength. Each look alone.
- **The step (added 25 Dec).** Stage 326 found on 24 Dec that a small code *folds* when it is trained long: a flexible reader still finds every factor, a straight line no longer does, and the
  estimate goes wrong although nothing is lost. So the codes are taken at one step for each kind of batches: the one of 10,000, 20,000, 30,000, 40,000 and 50,000 at which the *holding* codes leave the
  least error when the dimmed factor drives neither treatment nor outcome. The dimmed factor plays no part in that choice. The missing codes are taken at the same step.
- **It costs:** the missing codes leave at least .02 more bias than the holding ones because of this factor, with the 95% interval above 0.
- **By the amount the rule says:** the bias that goes away when the factor's true value is supplied, minus price × unread share, has its whole 95%
  interval inside ±.02.
- **The factor explains it:** with its true value supplied, the two kinds of codes differ by less than .02 (whole interval).
- All three: **the cost rule holds here too.** Otherwise each part gets its own word, as in stage 303.

**Rule 4. The quarter,** for a missed factor. *Brought back:* at least 8 of 10 hold it with either kind of batches. *Not brought back:* at most 2 with both, and
not climbing. *In some runs:* anything between. *No word* if the quarter's label-trained twins do not find it (below .60).

**Rule 5. Late or lost?**
- **The long runs of step 4.** *Late:* at least 4 of 5 hold the factor by 300,000 steps. *Lost, as far as we can see:* at most 1 of 5, and the median is not
  climbing over the last fifth. *Not settled:* anything else.
- **The law.** The time of a factor is the step at which the median read of its ten codes first passes .40. Stage 326 found that half the strength takes four
  times the steps (time goes with one over strength squared). *The same law here:* over the strengths that have a time of 1,000 steps or more (at least three
  are needed), the slope of log time against log strength is between −2.5 and −1.5, with its whole 95% interval (seeds redrawn).
- If a factor is late, the paper says so and gives the steps. It does not say "lost".

## What the answers would mean

| the disc | the stripes | what the paper can say |
|---|---|---|
| missed | missed | Contrastive learning also misses faint shared factors in pictures that are not brain scans, whether small or spread out. The claim is general. |
| missed | not shown | It also misses a small faint factor there. A faint one spread over the picture is learned. The claim is about small ones. |
| not shown | missed | It also misses a faint factor spread over the picture. The small one is learned. |
| not shown | not shown | The loss is not shown outside our simulator. The paper says so, and goes to MICCAI. |

- If similar batches hold a factor that random ones miss, the sentence adds: "with the usual random batches; batches of similar scenes keep it".
- If rule 5 says late, "misses" becomes "learns it too late", with the number of steps beside the twin's.

## Gates (if one fails, what it covers is not read)

- **Scenes.** The tests pass on the machine that trains, and the held-out scenes have the same checksums there.
- **Full strength.** With a kind of batches, each of the eight factors is held in at least 8 of 10 runs.
- **Training worked.** The right arguments, all steps, and a mean loss over the last 500 steps of at most .60 of the mean over the first 50, in every run (trial runs: .03
  to .43).
- **Untrained networks** read below .40 for the disc and the stripes at every dimmed strength.
- **The reader** gives the numbers of stage 326's reader again. Checked on three codes of the trial runs, eight own parts each: the largest difference is .010.
- **The estimate.** With all eight true factors the bias is within ±.03. Leaving the dimmed factor out adds .02 or more when it drives treatment and
  outcome, and stays within ±.02 when it does not.

## Described, no verdict

- The other seven factors in every setting, and how each reads as training goes on.
- When the label-trained twins find each factor, beside the contrastive networks.
- Folding: how well a straight line reads each factor at every step, beside the flexible reader; and the estimate at all five steps.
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
- **It is only late:** rule 5, and the reads at 22 steps.

## Checks so far

- **Tests:** all 37 pass with these files on the lab PC, on processors (24 Dec, 15:47; `test_scenes332.py`, `test_train332.py`, `test_read332.py`). Among them: dimming changes only its own layer and in proportion; no
  object reaches the disc; the two looks share nothing but the scene; many runs side by side give the same codes as each alone; the loss and the neighbours are the study's own.
- **The held-out scenes** have the same checksums on both computers (recorded in `scenes332.py`).
- **The dimmed factors are in the pictures.** Ridge regression on the raw pixels (10,000 scenes with labels) reads them with this R², painted and ink:

| R², painted / ink | × 0.05 | × 0.02 |
|---|---|---|
| disc | .82 / .75 | .71 / .56 |
| stripes | .82 / .83 | .71 / .76 |

- **No shortcut:** the disc cannot be read from the picture outside its own place (R² at most 0), and neither factor shows in a picture's mean brightness.
- **An untrained network** does not show them: at most .14 at full strength and .01 at × 0.4.
- **Not tested yet:** the trainer and the reader on a graphics card, where the noise is also drawn on the card. Before the pilot the scenes, the first steps and a few reads are compared there with the processor's.
- **One odd number, never explained:** one drawing on the Mac, under heavy load, gave the sun a wrong value; about 1,100 repeats did not. The runs will not use the Mac.

## Cost and place

- **Worked out, not yet timed on a graphics card.** One step of one run is 1.06 billion multiply-adds (32 scenes, two looks, forward and back). The lab PC's card did .97 trillion a second in stage 326.
- Pilot 15 runs, test 207, quarter up to 46: 268 runs of 50,000 steps, plus 10 runs on to 300,000. That is **about 5 hours, or up to 10 if small pictures use the card less well.** The pilot is about a
  quarter of an hour of it, up to half, and gives the true speed. Reading all codes takes up to an hour more. Ten more runs to 100,000 steps for each setting still climbing: about 10 minutes each.
- On one processor core a run takes 47 to 50 minutes, so the set would take more than a day on all the Mac's cores.
- **Place: the lab PC's card,** free since stage 326's runs ended (24 Dec, 20:45). Stage 335 (about 7 hours) waits for the same card; the two should run one after the other. Run:ai would also do: two
  Python files to copy and no data. Codes go to `/data/natalia/synthetic_banks/stage332/`, under 1 GB in all.
- Nothing starts without the user's OK. Still to write after it: the launcher, the script that applies these rules, and the cost step (stage 303's `cost303.py` on these factors).

## Expectation (mine, written at 08:35 before any network; low confidence)

- The scenes pass the pilot at the first try: 60%.
- With random batches the disc is missed at some strength: 80%, the stripes: 75%, both: 70%. With similar batches: the disc 65%, the stripes 55%.
- The law of stage 326 holds: 60%. **A guess to test beside it:** the contrastive loss must find a factor in both looks, so faintness counts twice (time
  goes with one over strength squared). Labels are not faint, so for the twin it counts once (one over strength).
- The cost rule holds: 85%. The quarter brings the disc back: 85%, the stripes: 50%.
- **After the trial runs** (still before any dimmed picture for a contrastive network): with random batches both factors are missed at × 0.02 (75%), the disc in some runs at × 0.05,
  and both are late rather than lost (70%).

## What this stage does not cover

- Photographs or other real pictures. One drawing program, one small network, batches of 32, one loss, codes of 11 units.
- Regions chosen without knowing where the disc is (stage 326 tests that on brain scans). Here only one quarter is trained.
