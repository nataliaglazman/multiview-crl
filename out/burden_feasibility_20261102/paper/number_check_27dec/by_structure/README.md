# Bias left by brain structure: the count behind the appendix's numbers (28 Dec 2026)

**Exploratory: no rules were written first, the groups were chosen after looking, and nothing here is a verdict.**

- `count.py` makes `by_structure.csv`: bias left by each model, the gap (autoencoder minus contrastive) and the percent less bias, with 95% intervals. Ten groups of the 253 FreeSurfer measures, five comparisons, both adjustments ("gentler" is `a tenth` in the part files, "usual" is `as now`). Group-level numbers only.
- **Part files**, on the cluster under `out/burden_feasibility_20261102/adni/`: `stage371/parts/bias_{F16,Ap,R1e,P1e,Se,Qe,T40}_side_{0..17}.npz` and `stage382/parts/bias_{C,R}_side_{0..17}.npz`. They hold measures by resamples, nobody's own values.
- **Method:** both scans' codes side by side, 272 people. Measures are averaged within a run, then the middle of three runs is taken per group and model; 1,000 draws of people and runs (seed 344). The 16-region comparison has one run of each model, so its interval covers people only.
- **Not loss-only:** against the tuned autoencoder, batches, learning rate and training length differ too; on the scans with drawn spots, batches and learning rate do.
- **Rounding:** `causal/stage382/by_structure/check_groups.csv` is right but keeps one decimal. Rounding it again to whole percents put five upper interval ends 1 too high (temporal horns at 1 mm and 2 mm whole brain, hippocampus at 2 mm, lateral ventricles and hippocampus with drawn spots). Round from `by_structure.csv` instead.
- **Check:** the gentler numbers agree with `check_groups.csv`, whose own program gives the same file from the same parts.
