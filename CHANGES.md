# Changes from v1 to v2 (errata)

Version 1 of this repository produced the numbers in the first preprint
(SSRN 6491060 / Zenodo 10.5281/zenodo.18986512). A check of that code against
the paper found problems that invalidate the main robustness claims. v2 fixes
them. **All v1 result numbers (0.9687 adversarial accuracy, robustness 1.0204,
and so on) must be treated as withdrawn** until replaced by v2 results.

The v1 files are kept unchanged in [`legacy/`](legacy/README.md).

## A. Evaluation and data leakage (critical)

| # | v1 problem | v2 fix |
|---|---|---|
| A1 | RL-BanglaBERT trained on all 520 adversarial samples (`adv_sample`). The "adversarial test" (`adv_eval`) was a 500-row subset of those same rows. | `adv_test.csv` is built from **test.csv** only and is never used in training or model selection (`src/build_adversarial.py`, with leakage assertions). |
| A2 | The same `adv_eval` set chose the RL checkpoint (model selection on the test set). | Checkpoints are selected on `adv_val.csv`, built from **val.csv** (`src/train.py`). |
| A3 | All 520 adversarial samples were perturbations of 290 **training** reviews, so every model was scored on noisy copies of its training data. | The perturbed test set covers 586 held-out test reviews. Perturbations that happen to equal a training sentence are rejected. |
| A4 | Baseline/mBERT were scored on 520 rows, RL on a different 500-row subset. | Every model is scored on the identical 605 clean + 4,260 perturbed test rows. |
| A5 | Generation was unseeded (`np.random.choice`, `random`), so it was not reproducible. | Seeded generator (`seed=2026`); file hashes in `data/adversarial_v2/manifest.json`, checked by the notebook. |
| A6 | "Adversarial" accuracy used random noise only. | Also reports **worst-of-K** accuracy: a review counts only if all of its K ≤ 8 perturbations (mean 7.3) are classified correctly. This is the model-dependent, adversarial measure. |
| A7 | "Label-preserving" perturbations were plain EDA. On these short reviews it deleted the aspect term or the negation in 6.1% of the perturbed test sentences (39% of the test reviews had at least one such sentence). | Constrained EDA (`src/perturb.py`): deletion/insertion only on an allow-list of 48 label-neutral words; swaps within one clause, never moving negations. Every perturbed sentence is audited by the generator (0 lost aspect terms, 0 lost negations). |

## B. Method and implementation bugs

| # | v1 problem | v2 fix |
|---|---|---|
| B1 | `old_log_probs = log_probs.detach()` from the same forward pass, so the PPO ratio was always 1 and clipping never happened (not PPO). | A rollout is stored first, then 4 clipped-surrogate updates; dropout is off during the PPO step. Logged: `ppo_clip_frac`, `ppo_approx_kl_old`. |
| B2 | Baseline head `Dropout-Linear-ReLU-Dropout-Linear` vs RL head with an inserted LayerNorm shifted the layer indices, so the **final classifier layers were not transferred** ("203/215"). | Baseline and RL share one head definition; `init_from_supervised` fails unless every baseline tensor is loaded (only the 4 value-head tensors are new). |
| B3 | The frozen KL reference was a copy of that partly random model. | The reference is the full trained baseline. |
| B4 | The 1.8 "clean reward scale" was never used (rewards were only computed on adversarial batches). | The scale is kept only where it acts (the PPO-only ablation). Papers must not claim a clean/adversarial reward asymmetry for the main model. |
| B5 | Floor described as a fixed 0.9254; it was actually `baseline val acc − 0.01`, different per seed (0.9287 / 0.9238 / 0.9205). | Same rule, stated honestly and logged per seed (`clean_acc_floor`). |
| B6 | Selection score `clean + 0.3·robustness` (undocumented). | `½·(clean val acc + perturbed val acc)` under the floor; epoch 0 (the baseline itself) is a candidate. |
| B7 | `itertools.cycle` replayed identical adversarial batches every epoch. | Re-shuffled every pass. |
| B8 | mBERT used a different head (single linear, dropout 0.3, pooler output), no warmup and no clipping, contradicting "same settings for all models". | One head and one recipe for every backbone. |
| B9 | Padding to 128 tokens although the longest review is 34. | Dynamic padding (same result, about 4–5× faster). |
| B10 | `F1` was the mean of aspect and sentiment weighted-F1 (not joint), which is why it exceeded joint accuracy. | Main F1 = macro-F1 over the 15 joint classes; the old metric is kept as `avg_weighted_f1`. |
| B11 | `np.std` (population SD, ddof=0), unstated. | Sample SD (ddof=1), stated. |

## C. Numbers in the paper that the code did not produce

| # | v1 paper | What the v1 logs actually show |
|---|---|---|
| C1 | Table 8 / Fig. 5: best epoch 15, adv acc 0.994 at epoch 19, CE loss 0.95, KL 0.6–1.1 | Hard-coded in notebook cell 9. The seed-42 log stopped at epoch 12 with best epoch 4; CE loss 0.14→0.04; KL ≈ 0.015. |
| C2 | Table 7 per-seed values | Differ from the logged per-seed values (e.g. RL adv acc logged 0.960 / 0.964 / 0.982). |
| C3 | Table 9 baseline convergence (epoch 1 val acc 0.5662) | Matches no seed (0.6275 / 0.5728 / 0.6242). |
| C4 | Table 2: balanced classes (~563 per aspect, ~940 per sentiment) | Data are imbalanced: food quality 911 vs cleanliness 274; positive 1,281 vs neutral 463 (train, dataset v2). See `data/dataset_statistics.md`. |
| C5 | "20% adversarial", "520 samples", "600 samples" | v1: 520 perturbations of 290 reviews = 15.6% of the mixed set. v2: 563 of 294 reviews = 16.6%. |
| C6 | 164,990,216 parameters for RL-BanglaBERT | That was the v1 baseline (Bangla-BERT, Sarker). v2 with BanglaBERT (csebuetnlp): baseline 110,621,960; RL-BanglaBERT 110,917,641 (incl. value head). Second backbone (Sarker): 164,991,752 / 165,287,433. |
| C7 | Ablation section | No ablation was run in v1. v2 runs `rl_no_kl`, `rl_ppo_only`, `rl_noln`. |
| C8 | "Statistically significant" | No test was run. v2 adds paired bootstrap and exact McNemar tests. |

In v2, every table and figure comes from `src/aggregate.py` (results),
`src/dataset_stats.py` (data) and `src/make_architecture_figure.py` (diagram).
Nothing is typed in by hand.

## D. New experiments in v2

* `aug_ce`: identical to RL-BanglaBERT but with cross-entropy instead of PPO on the perturbed batches. This is the control that shows whether RL adds anything beyond data augmentation.
* `continue_clean`: identical extra training with no perturbed data (controls for "more epochs").
* Ablations: `rl_no_kl`, `rl_ppo_only`, `baseline_noln` + `rl_noln`.
* **Backbone.** v1 used `sagorsarker/bangla-bert-base` (Bangla-BERT, Sarker 2020) while citing and naming
  the BanglaBERT of Bhattacharjee et al. (2022), which is a different model (`csebuetnlp/banglabert`,
  ELECTRA-base). In v2 the main backbone **is** `csebuetnlp/banglabert`, with the authors' required text
  normalizer, so the name "RL-BanglaBERT" is accurate. The core comparison (baseline, RL, Aug-CE) is
  repeated on Bangla-BERT (Sarker) as a second backbone (`sagor_*` experiments).

## E. Dataset version 2 (`src/fix_dataset.py`)

The first paper described the reviews as collected from online platforms. In
fact they come from two sources: some were **copied from public online
restaurant reviews** (as written or lightly edited) and the rest were **written
by the author** from a list of aspect terms, opinion phrases and context
phrases. The source of each review was not recorded. The dataset is a
controlled, partly semi-synthetic benchmark and is now described as such
(`data/README_data.md`). (The first release of version 2 said that all reviews
were written by the author; this was corrected on 4 December 2026.) An audit of version 1 found:

| # | v1 problem | v2 fix |
|---|---|---|
| E1 | 19 reviews had a wrong aspect label (6 also a wrong sentiment), e.g. a review about the ambiance labelled price/positive. | Corrected after review by the author (`data/label_corrections_v2.csv`): 17 train, 2 val, 0 test. |
| E2 | য়, ড়, ঢ় stored in two Unicode forms (44 words in both forms), so tokenizers saw two different words. | Every text in Unicode NFC (the form in the BanglaBERT vocabulary). |
| E3 | Misspelling চমৎপ্রদ (92 reviews) and two typos. | চমকপ্রদ; reviews 140 and 2147 fixed. |
| E4 | One validation review identical to a training review; one more after Unicode normalisation. | Both removed from validation (604 → 602; 4,028 → 4,026 reviews). |
| E5 | Template overlap, context shortcuts, neutral/positive inconsistency, first-aspect labelling of mixed reviews, single annotator. | Not fixable without new data; documented in `data/README_data.md` and in the paper's limitations. A character n-gram TF-IDF + logistic-regression baseline (0.83 joint accuracy) is reported for reference. |

Every change is listed in `data/dataset_changes_v2.csv`; the untouched v1 files
are in `data/v1_original/`.
