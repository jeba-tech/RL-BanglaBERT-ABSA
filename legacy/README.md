# Legacy (v1) files — do not use for results

These are the original files behind the first preprint, kept unchanged for
transparency. They contain the evaluation leakage and the other problems listed in
[`../CHANGES.md`](../CHANGES.md); their numbers must not be cited.

| File | Note |
|---|---|
| `notebook/absa-rl-banglabert.ipynb` | v1 training notebook. Adversarial "test" = subset of the RL training data; cell 9 hard-codes the convergence values used for Table 8 / Fig. 5. |
| `src/adversarial_generation.py` | v1 generator (unseeded, perturbs train.csv only). |
| `data/adversarial_data/train_with_adversarial.csv` | v1 mixed training set (2,819 clean + 520 perturbed). |
| `results/final_3seed_results.json` | v1 aggregated results (invalid; see CHANGES.md §A). |
| `figures/` | v1 figures; `fig2_rl_convergence.png` was drawn from hard-coded values. |
