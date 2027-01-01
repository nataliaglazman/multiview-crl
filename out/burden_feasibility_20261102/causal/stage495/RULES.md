# Stage 495: does the better graph take the network, or does the formula it is taught do as well?

Written 31 Dec 2026 before any number of this stage was made. Frozen: `frozen_at.txt`, `frozen.sha256`.

**Asked for by Natalia, 31 Dec 2026:** "Sure let's do both", to the question whether to run the formula comparison now, prepare the foundation model test, or do both. Lab PC only; no training; nothing is copied from the cluster.

## Why

The new network (stages 481, 487) is taught to say 292 numbers about a scan that can also be worked out by formula, without a network: fixed random filters, and mixtures of them that the T1-FLAIR pairs choose. Stage 493 (other session): in the 272 new people the formula agrees and reads as well as the network's answers (.645 and .308 against .641 and .307). Stage 491: the network's own code gives better graphs than the usual network (.657 against .584), its answers not shown (.639). Nobody has made a graph from the formula's numbers.

## The formula here

The exact weights are in one file on the cluster. Copying it is a question that the other session has put to Natalia, so it is not copied. Instead the weights are fitted again here, by the programs of stages 476 and 481, on the **783** of the 1,121 training people whose 2 mm scans are on this PC. No label is used. This formula has seen fewer pairs than the network, so it is held back a little: "the formula does as well" is the harder thing for it to reach.

Two versions, both chosen without a graph or a brain measure:

- **k**: weakly shared mixtures turned down by t = 1.25, as the network was asked to. Counterpart of the network's **answers** (s).
- **m**: t from stage 481's grid (0 to 4, steps of .25) at which T1 and FLAIR agree in the 272 people as nearly as possible as they do in the network's own **code** (n, .514). Counterpart of that code.

**Is the formula fitted here good enough?** GOOD ENOUGH if k's agreement is at least .615 and its reading of the 253 measures at least .298 (the exact formula: .645, .308). If TOO WEAK, only "the formula does as well" can be read; the other words of questions 1 and 2 are NOT READ.

## Test

Stage 331's test as in stages 418, 489 and 491: seven brain measures read from the code of both scans, 400 made-up studies with known causes, PC in the 272 people no network saw, F1 of the links between brain and table. Networks: three copies. Formula: one version, since nothing in it is drawn by chance but the filters, which are the same as the network's. 95% intervals from people and copies (stage 344's).

1. **(main) The network's code minus m.** FORMULA DOES AS WELL: the interval's upper end is below +.05. NEEDS THE NETWORK: at least +.05 and the interval above 0. Otherwise CAN'T TELL.
2. **The network's answers minus k.** The same words.
3. **m and k minus the usual network.** BETTER GRAPH: at least +.05 and the interval above 0. WORSE GRAPH: the same the other way. Otherwise NO CLEAR DIFFERENCE.

**In one line**

| 1 | 3, m | |
|---|---|---|
| FORMULA DOES AS WELL | BETTER GRAPH | the better graph comes from what is asked for, not from the network |
| FORMULA DOES AS WELL | other | the formula does as well as the network; its own lead over the usual network is not shown |
| NEEDS THE NETWORK | any | the better graph takes the network |
| CAN'T TELL, NOT READ | any | can't tell whether the better graph takes the network |

**Described only:** one scan type alone; links found by measure; the readings of the seven measures and of their own parts; the two formulas against each other; how agreement falls and rises with t.

## Gates. If one fails, nothing is read until it is explained.

1. The usual network, the new network's code and its answers repeat stage 491: F1 (both scans, one scan), agreement and reading of every copy within .005; measured values .934 within .001.
2. Codes given to other people: F1 at most .10.
3. A second program: raw numbers of six people by scipy (within 2% of a number's spread); the weights fitted again by other routines (products between people within .2%); the graphs of k and m by the second reader and PC (F1 and readings within .002); the same words.
4. What is kept holds no subject ID and no list as long as a group of people.

## Limits known now

- 2 mm only, like the new network. At 1 mm there is no copy of the new network, and no 1 mm scans are on this PC. Natalia, 15:51 GMT: "Is this for 2mm or 1mm? That might change the result also."
- "Formula" doesn't mean that nothing is learned: its weights come from the training people's pairs.
- The same 272 people have judged many stages. One draw of the filters.
- Whether the network keeps its answers better than the formula when a person moves or changes scanner is not tested here.

## Expected (mine, before anything was made)

1: FORMULA DOES AS WELL 55%, CAN'T TELL 40%, NEEDS THE NETWORK 5%. 2: FORMULA DOES AS WELL 65%. 3: m BETTER GRAPH 50%; k NO CLEAR DIFFERENCE 65%. Good enough: 80%.
