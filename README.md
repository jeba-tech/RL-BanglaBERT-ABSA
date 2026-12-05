# RL-BanglaBERT-ABSA (v2)

Perturbation-robust aspect-based sentiment analysis (ABSA) for Bangla restaurant
reviews, with hybrid supervised + reinforcement-learning (PPO) fine-tuning.

The model reads a Bangla review and predicts two things at once:
- **aspect**: ambiance, cleanliness, food quality, price or service
- **sentiment** towards it: negative, neutral or positive

> **v2 notice.** The first version of this code evaluated RL-BanglaBERT on
> perturbed sentences it had been trained on, and had several other problems.
> All v1 numbers are withdrawn. See [`CHANGES.md`](CHANGES.md) for the full list
> and fixes; the v1 files are in [`legacy/`](legacy/README.md).

## Results

v2 results, three seeds (42, 123, 456), test set; mean ± sample SD. Every number,
table and figure is generated from the run logs by `src/aggregate.py` into
`runs/report/` (`tables.md`, `tables.tex`, `figures/`, `summary.json`). Nothing is
typed in by hand.

| Model | Clean acc | Pert. acc | Worst-of-K | Robustness |
|---|---|---|---|---|
| BanglaBERT (baseline) | 0.9548 ± 0.0067 | 0.9528 ± 0.0038 | 0.9289 ± 0.0043 | 0.9959 ± 0.0039 |
| mBERT | 0.9592 ± 0.0034 | 0.9526 ± 0.0047 | 0.9113 ± 0.0104 | 0.9927 ± 0.0017 |
| Clean-continuation control | 0.9559 ± 0.0083 | 0.9521 ± 0.0038 | 0.9261 ± 0.0039 | 0.9940 ± 0.0053 |
| Aug-CE control (no RL) | 0.9598 ± 0.0019 | 0.9531 ± 0.0028 | 0.9283 ± 0.0034 | 0.9915 ± 0.0021 |
| **RL-BanglaBERT** | 0.9581 ± 0.0025 | 0.9552 ± 0.0056 | 0.9317 ± 0.0059 | 0.9954 ± 0.0033 |

**Main finding (negative for RL).** RL-BanglaBERT is not measurably more robust
than the baseline or than the augmentation control that uses the same perturbed
data with cross-entropy (worst-of-K: +0.28 points vs baseline, p = 0.60; +0.34
points vs Aug-CE, p = 0.47, paired bootstrap; no per-seed McNemar test
significant). The same holds on the second encoder. The encoder matters more:
BanglaBERT is significantly more robust than Bangla-BERT (Sarker) (worst-of-K
+3.24 points, p < 0.001) and RL-BanglaBERT more robust than mBERT (+2.05 points,
p = 0.007). Without the KL term or without the supervised step, the hybrid
training loses clean accuracy and the selection keeps the baseline. Full tables:
[`runs/report/tables.md`](runs/report/tables.md).

## Evaluation protocol

| Set | Built from | Size | Used for |
|---|---|---|---|
| Clean train | `train.csv` | 2,819 | training (all models) |
| Perturbed train | train reviews | 563 (294 reviews) | training (RL-BanglaBERT, Aug-CE) |
| Clean val / perturbed val | `val.csv` | 602 / 2,240 | checkpoint selection only |
| Clean test | `test.csv` | 605 | final evaluation only |
| Perturbed test | test reviews | 4,260 (586 reviews × up to 8, mean 7.3) | final evaluation only |

The data are **dataset version 2** (`src/fix_dataset.py`): Unicode NFC, 19 label
corrections, spelling fixes and 2 duplicate validation reviews removed; see
[`data/README_data.md`](data/README_data.md). The reviews come from two sources
that were not recorded separately: some were copied (as written or lightly edited)
from restaurant reviews posted publicly on online review sites, and the rest were
written by the author from a phrase list. It is a controlled, partly semi-synthetic
benchmark; see the data documentation for details and the ethics note.

Perturbations are word-level operations in the style of EDA (Wei & Zou, 2019):
random deletion (p = 0.10), random swap (max(1, n/8) swaps), random insertion of
duplicated words (max(1, n/10)), and mixed (deletion p = 0.08, then one swap).
They are **constrained to be label-preserving** (`src/perturb.py`): deletion and
insertion only touch an allow-list of 48 label-neutral function words, and swaps
stay within one clause and never move a negation. The generator audits every
perturbed sentence (no aspect term or negation is ever lost).

Metrics:
- **joint accuracy**: aspect and sentiment both correct.
- **joint macro-F1** over the 15 joint classes.
- **perturbed accuracy**: mean over all perturbations.
- **worst-of-K accuracy**: a review counts only if all of its K ≤ 8 perturbations are correct.
- **robustness**: perturbed accuracy ÷ clean accuracy on the same reviews.

Results are reported as mean ± sample SD over seeds 42, 123 and 456. Comparisons use
a paired bootstrap over test reviews plus exact McNemar tests.

## Models and experiments (`src/experiments.py`)

Backbones:
- **Main: BanglaBERT**, `csebuetnlp/banglabert` (Bhattacharjee et al., Findings of NAACL 2022), an
  ELECTRA-base discriminator. Its text normalizer is required (model card) and is applied to every
  input: `pip install git+https://github.com/csebuetnlp/normalizer` (CC BY-NC-SA 4.0, so it is
  installed, not bundled).
- **Second: Bangla-BERT**, `sagorsarker/bangla-bert-base` (Sarker, 2020), a BERT-base model. It is
  used to check that the method is not specific to one encoder (experiment names start with `sagor_`).
- **mBERT**, `bert-base-multilingual-cased`: multilingual reference.

| Name | What it is |
|---|---|
| `baseline` | BanglaBERT, cross-entropy fine-tuning |
| `mbert` | mBERT, same head and recipe |
| `rl` | **RL-BanglaBERT**: from `baseline`; CE on clean batches + PPO on perturbed batches, KL(π_ref ‖ π_θ) to the frozen baseline |
| `aug_ce` | control: same as `rl` but CE instead of PPO on perturbed batches (is it the RL, or the data?) |
| `continue_clean` | control: same extra training, no perturbed data |
| `rl_no_kl`, `rl_ppo_only`, `rl_noln` (+`baseline_noln`) | ablations |
| `sagor_baseline`, `sagor_rl`, `sagor_aug_ce` | the core comparison repeated on Bangla-BERT (Sarker) |

Plans (`run_all.py --plan`): `core`, `all` (main backbone with controls and ablations), and `full`
(`all` + the second backbone; used for the paper).

Architecture: [`figures/fig_architecture.png`](figures/fig_architecture.png).

The full hyperparameter list is `DEFAULTS` in `src/run_experiment.py`.
- Supervised runs: 10 epochs, lr 1e-5, batch 16, AdamW (weight decay 0.01), 10% warmup, gradient clip 1.0.
- Hybrid runs: up to 20 epochs, lr 5e-6, batch 32, KL weight 0.4.
- PPO: clip ε 0.1, 4 PPO epochs per rollout, value coefficient 0.5, entropy coefficient 0.01.
- Early stopping: patience 8.

## Reproduce

**On Kaggle (GPU):** open `notebook/rl_banglabert_v2_kaggle.ipynb` and follow the
first cell (accelerator **GPU T4 x2**: two runs execute in parallel). One seed per notebook.
The notebook is generated by `notebook/_make_notebook.py`.

**Anywhere with a GPU:**
```bash
pip install -r requirements.txt
pip install git+https://github.com/csebuetnlp/normalizer   # BanglaBERT text normalizer
python src/build_adversarial.py --data_dir data      # optional: re-creates data/adversarial_v2 (hash-checked)
python src/run_all.py --plan full --seeds 42 123 456 --data_dir data --out_dir runs
python src/aggregate.py --runs_dir runs              # tables, statistics, figures -> runs/report/
python src/dataset_stats.py --data_dir data          # dataset tables -> data/dataset_statistics.*
```
Runs are resumable: finished runs are skipped.

**Smoke test (CPU; tiny random model, numbers meaningless):**
```bash
python src/run_all.py --plan full --seeds 42 --out_dir runs_smoke --smoke
```

## Repository layout
```
data/processed_data/      clean train/val/test splits + label mappings
data/adversarial_v2/      perturbed train/val/test sets + manifest (seed, counts, hashes, leakage checks)
data/dataset_statistics.* dataset tables for the paper (generated)
src/                      all code (see module docstrings)
notebook/                 Kaggle runner
figures/                  architecture diagram (generated)
legacy/                   v1 files (do not use)
```

## Citation
```bibtex
@misc{fawjia2026rlbanglabert,
  title  = {Adversarially Robust Aspect-Based Sentiment Analysis for Low-Resource Languages:
            A Reinforcement Learning Framework with Bangla as a Case Study},
  author = {Fawjia, Jeba},
  year   = {2026},
  note   = {Code and data, version 2.0.0},
  doi    = {10.5281/zenodo.18986511},
  url    = {https://doi.org/10.5281/zenodo.18986511}
}
```
The DOI is the Zenodo concept DOI: it always leads to the latest version of the
code and data. The paper is on SSRN (abstract 6491060, revised version):
<https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6491060>.

## License
MIT — see [LICENSE](LICENSE).
