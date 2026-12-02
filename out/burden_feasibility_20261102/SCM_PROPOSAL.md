# Proposal: a causal model for the synthetic bank with its causes in the tabular data (26 Nov)

Status: a proposal for the user to accept, change or reject. Nothing is built. Numbers marked **ADNI** were computed on
26 Nov from `~/ADNI/ADNIMERGE_23Oct2024.csv` (baseline visits, FreeSurfer volumes); numbers marked **placeholder**
wait for tables that are not on the PC.

## 1. Why

- **The current bank asserts causal links between brain structures.** `bank.py --causal` draws the seven rendered
  factors from a chain: brain → ventricle → burden → temporal ← thickness ← brain, temporal → sulcal, left–right on
  its own (`CAUSAL_EDGES`). Each child is a leaky ReLU of a weighting of its parents plus 0.4 × its own noise.
- **Most of these edges have no biological basis, and none can be shown from scans taken at one time.** Ventricle size
  does not cause white-matter lesions, and lesions do not cause temporal atrophy; all three are driven by age and by
  disease processes. Between structures, only two links are mechanical: tissue loss leaves space that cerebrospinal
  fluid fills (ventricles, sulci), and cortical thinning widens the sulci.
- **ADNI shows mostly shared causes, some of them hidden** (1,788 subjects at baseline):
  - age, sex, head size (ICV) and APOE4 explain 16–59% of each volume's variance;
  - correlations of .39–.65 between structures remain once they are accounted for, so there are causes the table does
    not hold (a continuous neurodegeneration process; amyloid PET adds only .01–.07);
  - given head size, more ventricle goes with less tissue (−.22 to −.38): the mechanical link.
- **What it changes for the work.**
  - The representation results do not depend on the direction of the links. Yao et al.'s block identifiability allows
    any dependence between content factors; what makes a matched-width code drop a factor is how strongly the factors
    are correlated and how visibly each view shows them (stage 58: removing the links changes which factor is
    dropped, not whether one is).
  - The causal claims do depend on it. "PC recovers the graph among the image factors" (decoded image graph F1 .84
    against the truth's .85) tests edges that real brains probably lack. With shared causes, the questions that stay
    meaningful are tabular causes → image factors, image factors → outcomes, adjusting for the image block, and the
    block node for what is not measured; between image factors, the honest output is confounding (bidirected edges in
    FCI), not direction.
  - The bank's ventricle–burden dependence may be stronger than real (ventricle explains ~70% of burden there). If
    so, burden's own part is easier to hold on a realistic bank. The UC Davis lesion table answers this.

## 2. The proposed model

Drawn per subject, in this order. The renderer is unchanged: only the draw of `z_content` changes, and each factor is
rescaled to the current bank's mean and SD so the renderer sees the same range.

- **Observed tabular parents** (stored per subject, as the bank's tabular data):
  - age (normal, mean 73.3, SD 7.2; **ADNI**), sex (53% male; **ADNI**);
  - head size, ICV, depending on sex (men 1.12 pooled SDs larger; **ADNI**);
  - APOE4 alleles 0 / 1 / 2 with probabilities .54 / .36 / .10 (**ADNI**);
  - vascular risk, one continuous score rising with age (**placeholder**; ADNI's medical-history and vitals tables
    would calibrate it).
- **Hidden processes** (drawn, never stored as observed; they make the image factors correlate beyond the table):
  - N, neurodegeneration, from age and APOE4;
  - V, small-vessel disease, from age and vascular risk.
- **Image factors** (the renderer's seven), each a leaky ReLU of weighted parents plus its own noise, as now:

  | factor | parents |
  |---|---|
  | brain (tissue volume) | head size, sex, age, N |
  | ventricle | head size, age, N, and brain (negative given head size: the mechanical link) |
  | burden (lesion load) | age, V |
  | thickness | age, sex, N |
  | temporal (medial temporal atrophy) | age, N (strongly); APOE4 acts through N |
  | sulcal | thickness (negative: the second mechanical link), age |
  | left–right | own noise only |

- **Outcome** (a tabular child, for image → outcome tasks): cognition, from N, temporal, burden and age; a diagnosis
  can be a threshold on it. In ADNI the volumes add a lot to the parents here: MMSE R² .12 from age, sex, head size
  and APOE4, .36 with the volumes; ADAS13 .14 → .48 (**ADNI**).
- **Own parts** stay each image factor's own noise, now independent of every parent, hidden processes included. The
  bank stores them, so no tool has to invert the model.

## 3. Calibration targets

The weights and noise scales are fitted to these, on 100,000 simulated subjects with no rendering (a small script),
and stored in `reference/` so every bank is reproducible.

**ADNI**, standardized effects (SD of the volume per unit):

| volume | age per decade | male (given head size) | head size per SD | APOE4 per allele | R² from these four |
|---|---|---|---|---|---|
| whole brain (brain) | −.45 | +.30 | +.63 | −.17 | .59 |
| ventricles (ventricle) | +.44 | −.02 | +.52 | +.05 | .38 |
| hippocampus (temporal) | −.59 | +.17 | +.17 | −.43 | .27 |
| entorhinal | −.36 | +.29 | +.13 | −.36 | .16 |
| middle temporal | −.35 | +.27 | +.37 | −.26 | .28 |

**ADNI**, correlations between volumes, raw → given age, sex, head size and APOE4:

| pair | raw | given the parents |
|---|---|---|
| whole brain – ventricles | +.11 | −.32 |
| whole brain – hippocampus | +.59 | +.57 |
| ventricles – hippocampus | −.29 | −.38 |
| hippocampus – entorhinal | +.66 | +.59 |
| hippocampus – middle temporal | +.61 | +.53 |
| whole brain – middle temporal | +.75 | +.65 |

**Placeholders** until the tables are pulled from the Mac or the cluster (`data_local/freesurfer.csv`, the UC Davis
lesion table):
- burden: rises with age and vascular risk; its correlation with ventricles given the parents, weak to moderate;
- thickness: falls with age and with N;
- sulcal: rises with age and as thickness falls;
- left–right: no parents.

## 4. What changes in the code

- `bank.py --scm tabular`, beside `--causal`. The old chain bank stays as a stress test with one strong dependence.
  The new mode writes `{split}_tab.npy` (age, sex, head size, APOE4, vascular risk, cognition) with its column names,
  `{split}_own.npy` (each image factor's own noise), and `causal_adj.npy` over every node with a mask of the observed
  ones.
- `own_variation.py` and `causal_bundle.py` read the stored own noise when it is there, instead of inverting the SCM.
- `eval.causal.tabular_benchmark` takes the bank's own tabular columns, replacing the synthetic covariates and the
  tabular causes built from own noise. Its discovery truth comes from d-separation with N and V hidden: tabular →
  image edges, image → cognition edges, and bidirected (confounded) image–image pairs for FCI.
- No change to the renderer, `warm.py` or any trained run.

## 5. What it would test

- **Representation:** hold rates at 8 units on the new bank, and which factor is at risk when the correlations are
  ADNI's rather than the chain's.
- **Causal:** recovering tabular → image edges (for example APOE4 → temporal through N); image factors → cognition;
  the effect of a tabular treatment on cognition, adjusting for the code; image–image pairs read as confounded.
- **Transfer to ADNI:** the same analyses run on ADNI's real tabular data, with the bank as the case where the truth is
  known.

## 6. Cost

- Calibration script, about half a day; `bank.py` mode, about a day; the readers and the benchmark, about a day.
- Rendering a bank of the current size: a few minutes on 8 workers. Then the recipe's runs and reports as for any
  bank: one A100 job for five seeds, about 2 hours.

## 7. Decisions for you

1. The tabular parents: age, sex, head size, APOE4 and vascular risk, or a different set.
2. Hidden processes N and V: recommended, because ADNI's correlations between structures stay at .39–.65 after the
   measured parents.
3. Whether the paper drops "recovering the graph among image factors" for tabular → image and image → outcome
   discovery.
4. Pulling FreeSurfer's thickness and sulcal measures and the UC Davis lesion table from the Mac or the cluster, to
   replace the placeholders.
