## Table A. Main results (test set)
| Model | Seeds | Clean acc | Clean F1 | Pert. acc | Pert. F1 | Worst-of-K | Robustness |
|---|---|---|---|---|---|---|---|
| BanglaBERT | 3 | 0.9548 ± 0.0067 | 0.9319 ± 0.0144 | 0.9528 ± 0.0038 | 0.9254 ± 0.0088 | 0.9289 ± 0.0043 | 0.9959 ± 0.0039 |
| mBERT | 3 | 0.9592 ± 0.0034 | 0.9422 ± 0.0069 | 0.9526 ± 0.0047 | 0.9327 ± 0.0098 | 0.9113 ± 0.0104 | 0.9927 ± 0.0017 |
| Clean-continuation control | 3 | 0.9559 ± 0.0083 | 0.9347 ± 0.0168 | 0.9521 ± 0.0038 | 0.9264 ± 0.0102 | 0.9261 ± 0.0039 | 0.9940 ± 0.0053 |
| Aug-CE control (no RL) | 3 | 0.9598 ± 0.0019 | 0.9421 ± 0.0047 | 0.9531 ± 0.0028 | 0.9289 ± 0.0046 | 0.9283 ± 0.0034 | 0.9915 ± 0.0021 |
| RL-BanglaBERT (proposed) | 3 | 0.9581 ± 0.0025 | 0.9411 ± 0.0024 | 0.9552 ± 0.0056 | 0.9341 ± 0.0069 | 0.9317 ± 0.0059 | 0.9954 ± 0.0033 |
Acc = joint (aspect and sentiment both correct). F1 = macro-F1 over joint classes. Pert. = label-preserving word-level perturbations of the held-out test reviews (up to 8 per review, mean 7.3). Worst-of-K = review counted correct only if all of its perturbations are correct. Robustness = Pert. acc / clean acc on the same reviews. Mean ± sample SD over seeds.

## Table A2. Second backbone: Bangla-BERT (Sarker, 2020)
| Model | Seeds | Clean acc | Clean F1 | Pert. acc | Pert. F1 | Worst-of-K | Robustness |
|---|---|---|---|---|---|---|---|
| Bangla-BERT (Sarker) | 3 | 0.9581 ± 0.0034 | 0.9413 ± 0.0083 | 0.9457 ± 0.0024 | 0.9268 ± 0.0055 | 0.8965 ± 0.0052 | 0.9867 ± 0.0012 |
| Aug-CE on Bangla-BERT (Sarker) | 3 | 0.9625 ± 0.0058 | 0.9482 ± 0.0107 | 0.9507 ± 0.0072 | 0.9336 ± 0.0111 | 0.9050 ± 0.0097 | 0.9872 ± 0.0025 |
| RL on Bangla-BERT (Sarker) | 3 | 0.9631 ± 0.0025 | 0.9512 ± 0.0051 | 0.9495 ± 0.0015 | 0.9333 ± 0.0022 | 0.9010 ± 0.0068 | 0.9853 ± 0.0018 |
Same data, recipe and metrics as Table A; only the encoder differs.

## Table B. Per-seed results
| Model | Seed | Best epoch | Clean acc | Clean F1 | Pert. acc | Pert. F1 | Worst-of-K | Robustness |
|---|---|---|---|---|---|---|---|---|
| BanglaBERT | 42 | 9 | 0.9587 | 0.9436 | 0.9533 | 0.9294 | 0.9334 | 0.9922 |
| BanglaBERT | 123 | 6 | 0.9587 | 0.9363 | 0.9563 | 0.9315 | 0.9249 | 0.9954 |
| BanglaBERT | 456 | 7 | 0.9471 | 0.9159 | 0.9488 | 0.9153 | 0.9283 | 1.0000 |
| mBERT | 42 | 6 | 0.9603 | 0.9387 | 0.9526 | 0.9280 | 0.9061 | 0.9915 |
| mBERT | 123 | 9 | 0.9620 | 0.9501 | 0.9573 | 0.9439 | 0.9232 | 0.9946 |
| mBERT | 456 | 9 | 0.9554 | 0.9377 | 0.9479 | 0.9262 | 0.9044 | 0.9919 |
| Clean-continuation control | 42 | 3 | 0.9570 | 0.9401 | 0.9512 | 0.9287 | 0.9283 | 0.9918 |
| Clean-continuation control | 123 | 10 | 0.9636 | 0.9482 | 0.9563 | 0.9352 | 0.9215 | 0.9901 |
| Clean-continuation control | 456 | 0 | 0.9471 | 0.9159 | 0.9488 | 0.9153 | 0.9283 | 1.0000 |
| Aug-CE control (no RL) | 42 | 2 | 0.9587 | 0.9370 | 0.9528 | 0.9251 | 0.9283 | 0.9917 |
| Aug-CE control (no RL) | 123 | 10 | 0.9587 | 0.9464 | 0.9505 | 0.9276 | 0.9249 | 0.9893 |
| Aug-CE control (no RL) | 456 | 14 | 0.9620 | 0.9429 | 0.9561 | 0.9340 | 0.9317 | 0.9934 |
| RL-BanglaBERT (proposed) | 42 | 12 | 0.9603 | 0.9436 | 0.9615 | 0.9420 | 0.9386 | 0.9990 |
| RL-BanglaBERT (proposed) | 123 | 6 | 0.9587 | 0.9411 | 0.9535 | 0.9303 | 0.9283 | 0.9925 |
| RL-BanglaBERT (proposed) | 456 | 19 | 0.9554 | 0.9388 | 0.9507 | 0.9298 | 0.9283 | 0.9948 |
| RL w/o KL | 42 | 0 | 0.9587 | 0.9436 | 0.9533 | 0.9294 | 0.9334 | 0.9922 |
| RL w/o KL | 123 | 3 | 0.9537 | 0.9395 | 0.9531 | 0.9341 | 0.9283 | 0.9973 |
| RL w/o KL | 456 | 0 | 0.9471 | 0.9159 | 0.9488 | 0.9153 | 0.9283 | 1.0000 |
| RL, PPO only (no CE) | 42 | 0 | 0.9587 | 0.9436 | 0.9533 | 0.9294 | 0.9334 | 0.9922 |
| RL, PPO only (no CE) | 123 | 0 | 0.9587 | 0.9363 | 0.9563 | 0.9315 | 0.9249 | 0.9954 |
| RL, PPO only (no CE) | 456 | 0 | 0.9471 | 0.9159 | 0.9488 | 0.9153 | 0.9283 | 1.0000 |
| RL w/o LayerNorm | 42 | 6 | 0.9603 | 0.9427 | 0.9577 | 0.9369 | 0.9386 | 0.9951 |
| RL w/o LayerNorm | 123 | 3 | 0.9587 | 0.9420 | 0.9547 | 0.9341 | 0.9317 | 0.9937 |
| RL w/o LayerNorm | 456 | 18 | 0.9554 | 0.9386 | 0.9549 | 0.9346 | 0.9283 | 0.9975 |
| BanglaBERT w/o LayerNorm | 42 | 6 | 0.9554 | 0.9374 | 0.9542 | 0.9305 | 0.9386 | 0.9967 |
| BanglaBERT w/o LayerNorm | 123 | 8 | 0.9587 | 0.9434 | 0.9568 | 0.9384 | 0.9317 | 0.9959 |
| BanglaBERT w/o LayerNorm | 456 | 10 | 0.9587 | 0.9395 | 0.9528 | 0.9276 | 0.9249 | 0.9935 |
| Bangla-BERT (Sarker) | 42 | 8 | 0.9554 | 0.9359 | 0.9437 | 0.9218 | 0.8908 | 0.9875 |
| Bangla-BERT (Sarker) | 123 | 8 | 0.9620 | 0.9508 | 0.9484 | 0.9327 | 0.9010 | 0.9853 |
| Bangla-BERT (Sarker) | 456 | 9 | 0.9570 | 0.9372 | 0.9451 | 0.9259 | 0.8976 | 0.9872 |
| Aug-CE on Bangla-BERT (Sarker) | 42 | 4 | 0.9570 | 0.9396 | 0.9427 | 0.9229 | 0.8942 | 0.9847 |
| Aug-CE on Bangla-BERT (Sarker) | 123 | 9 | 0.9686 | 0.9602 | 0.9568 | 0.9451 | 0.9130 | 0.9871 |
| Aug-CE on Bangla-BERT (Sarker) | 456 | 11 | 0.9620 | 0.9449 | 0.9526 | 0.9327 | 0.9078 | 0.9897 |
| RL on Bangla-BERT (Sarker) | 42 | 3 | 0.9603 | 0.9457 | 0.9486 | 0.9308 | 0.8942 | 0.9873 |
| RL on Bangla-BERT (Sarker) | 123 | 18 | 0.9636 | 0.9521 | 0.9486 | 0.9343 | 0.9010 | 0.9838 |
| RL on Bangla-BERT (Sarker) | 456 | 11 | 0.9653 | 0.9558 | 0.9512 | 0.9349 | 0.9078 | 0.9848 |

## Table C. Ablations and controls
| Variant | Seeds | Clean acc | Pert. acc | Worst-of-K | Robustness |
|---|---|---|---|---|---|
| RL-BanglaBERT (proposed) | 3 | 0.9581 ± 0.0025 | 0.9552 ± 0.0056 | 0.9317 ± 0.0059 | 0.9954 ± 0.0033 |
| RL w/o KL | 3 | 0.9532 ± 0.0058 | 0.9517 ± 0.0025 | 0.9300 ± 0.0030 | 0.9965 ± 0.0040 |
| RL, PPO only (no CE) | 3 | 0.9548 ± 0.0067 | 0.9528 ± 0.0038 | 0.9289 ± 0.0043 | 0.9959 ± 0.0039 |
| RL w/o LayerNorm | 3 | 0.9581 ± 0.0025 | 0.9558 ± 0.0017 | 0.9329 ± 0.0052 | 0.9954 ± 0.0019 |
| BanglaBERT w/o LayerNorm | 3 | 0.9576 ± 0.0019 | 0.9546 ± 0.0020 | 0.9317 ± 0.0068 | 0.9954 ± 0.0017 |
| Aug-CE control (no RL) | 3 | 0.9598 ± 0.0019 | 0.9531 ± 0.0028 | 0.9283 ± 0.0034 | 0.9915 ± 0.0021 |
| Clean-continuation control | 3 | 0.9559 ± 0.0083 | 0.9521 ± 0.0038 | 0.9261 ± 0.0039 | 0.9940 ± 0.0053 |

## Table D. Perturbed-test joint accuracy by method
| Model | Deletion | Insertion | Mixed | Swap |
|---|---|---|---|---|
| BanglaBERT | 0.9564 ± 0.0046 | 0.9519 ± 0.0066 | 0.9507 ± 0.0022 | 0.9530 ± 0.0043 |
| mBERT | 0.9613 ± 0.0023 | 0.9577 ± 0.0046 | 0.9504 ± 0.0039 | 0.9433 ± 0.0079 |
| Clean-continuation control | 0.9568 ± 0.0050 | 0.9510 ± 0.0066 | 0.9510 ± 0.0020 | 0.9507 ± 0.0040 |
| Aug-CE control (no RL) | 0.9594 ± 0.0029 | 0.9498 ± 0.0059 | 0.9507 ± 0.0082 | 0.9539 ± 0.0010 |
| RL-BanglaBERT (proposed) | 0.9587 ± 0.0057 | 0.9544 ± 0.0087 | 0.9525 ± 0.0044 | 0.9562 ± 0.0045 |
| Bangla-BERT (Sarker) | 0.9507 ± 0.0024 | 0.9525 ± 0.0035 | 0.9410 ± 0.0037 | 0.9401 ± 0.0049 |
| Aug-CE on Bangla-BERT (Sarker) | 0.9530 ± 0.0051 | 0.9547 ± 0.0045 | 0.9466 ± 0.0095 | 0.9493 ± 0.0093 |
| RL on Bangla-BERT (Sarker) | 0.9541 ± 0.0007 | 0.9559 ± 0.0018 | 0.9445 ± 0.0010 | 0.9447 ± 0.0033 |

## Table E. Paired significance tests
| Comparison | Metric | Diff (pp) | 95% CI (pp) | p (bootstrap) | McNemar p per seed |
|---|---|---|---|---|---|
| RL-BanglaBERT (proposed) vs BanglaBERT | Clean acc | +0.33 | [-0.22, +0.88] | 0.2358 | 1, 1, 0.227 |
| RL-BanglaBERT (proposed) vs BanglaBERT | Pert. acc | +0.24 | [-0.29, +0.76] | 0.3780 | — |
| RL-BanglaBERT (proposed) vs BanglaBERT | Worst-of-K | +0.28 | [-0.68, +1.19] | 0.5950 | 0.648, 0.839, 1 |
| RL-BanglaBERT (proposed) vs Aug-CE control (no RL) | Clean acc | -0.17 | [-0.55, +0.22] | 0.4520 | 1, 1, 0.344 |
| RL-BanglaBERT (proposed) vs Aug-CE control (no RL) | Pert. acc | +0.21 | [-0.24, +0.64] | 0.3428 | — |
| RL-BanglaBERT (proposed) vs Aug-CE control (no RL) | Worst-of-K | +0.34 | [-0.57, +1.25] | 0.4736 | 0.345, 0.839, 0.804 |
| RL-BanglaBERT (proposed) vs mBERT | Clean acc | -0.11 | [-1.10, +0.88] | 0.8452 | 1, 0.815, 1 |
| RL-BanglaBERT (proposed) vs mBERT | Pert. acc | +0.27 | [-0.61, +1.16] | 0.5394 | — |
| RL-BanglaBERT (proposed) vs mBERT | Worst-of-K | +2.05 | [+0.57, +3.58] | 0.0070 | 0.0054, 0.728, 0.0385 |
| RL-BanglaBERT (proposed) vs Clean-continuation control | Clean acc | +0.22 | [-0.28, +0.72] | 0.4206 | 0.727, 0.508, 0.227 |
| RL-BanglaBERT (proposed) vs Clean-continuation control | Pert. acc | +0.31 | [-0.14, +0.78] | 0.1790 | — |
| RL-BanglaBERT (proposed) vs Clean-continuation control | Worst-of-K | +0.57 | [-0.34, +1.48] | 0.2470 | 0.263, 0.523, 1 |
| Aug-CE control (no RL) vs BanglaBERT | Clean acc | +0.50 | [-0.00, +1.05] | 0.0726 | 1, 1, 0.0117 |
| Aug-CE control (no RL) vs BanglaBERT | Pert. acc | +0.03 | [-0.47, +0.52] | 0.9078 | — |
| Aug-CE control (no RL) vs BanglaBERT | Worst-of-K | -0.06 | [-0.85, +0.74] | 0.9124 | 0.549, 1, 0.824 |
| RL on Bangla-BERT (Sarker) vs Bangla-BERT (Sarker) | Clean acc | +0.50 | [-0.33, +1.38] | 0.2624 | 0.581, 1, 0.267 |
| RL on Bangla-BERT (Sarker) vs Bangla-BERT (Sarker) | Pert. acc | +0.38 | [-0.31, +1.05] | 0.2892 | — |
| RL on Bangla-BERT (Sarker) vs Bangla-BERT (Sarker) | Worst-of-K | +0.46 | [-0.68, +1.65] | 0.4716 | 0.86, 1, 0.345 |
| RL on Bangla-BERT (Sarker) vs Aug-CE on Bangla-BERT (Sarker) | Clean acc | +0.06 | [-0.44, +0.61] | 0.8708 | 0.754, 0.453, 0.727 |
| RL on Bangla-BERT (Sarker) vs Aug-CE on Bangla-BERT (Sarker) | Pert. acc | -0.13 | [-0.56, +0.30] | 0.5720 | — |
| RL on Bangla-BERT (Sarker) vs Aug-CE on Bangla-BERT (Sarker) | Worst-of-K | -0.40 | [-1.42, +0.63] | 0.4518 | 1, 0.23, 1 |
| BanglaBERT vs Bangla-BERT (Sarker) | Clean acc | -0.33 | [-1.32, +0.66] | 0.5438 | 0.815, 0.815, 0.238 |
| BanglaBERT vs Bangla-BERT (Sarker) | Pert. acc | +0.71 | [-0.24, +1.64] | 0.1490 | — |
| BanglaBERT vs Bangla-BERT (Sarker) | Worst-of-K | +3.24 | [+1.48, +5.01] | 0.0002 | 0.000247, 0.0436, 0.0114 |
Paired bootstrap over test reviews (10,000 resamples; the perturbations of a review are resampled together), on the difference averaged over seeds. McNemar: exact two-sided test per seed. No test is done on the 'Pert. acc' rows per seed because perturbations of one review are not independent.

## Table F. Training details (from logs)
| Model | Seed | Best epoch | Epochs run | Clean floor | Mean epoch time (s) | Parameters |
|---|---|---|---|---|---|---|
| BanglaBERT | 42 | 9 | 10 | — | 17 | 110,621,960 |
| BanglaBERT | 123 | 6 | 10 | — | 17 | 110,621,960 |
| BanglaBERT | 456 | 7 | 10 | — | 16 | 110,621,960 |
| mBERT | 42 | 6 | 10 | — | 30 | 178,448,648 |
| mBERT | 123 | 9 | 10 | — | 30 | 178,448,648 |
| mBERT | 456 | 9 | 10 | — | 30 | 178,448,648 |
| Clean-continuation control | 42 | 3 | 11 | 0.9435 | 15 | 110,917,641 |
| Clean-continuation control | 123 | 10 | 18 | 0.9368 | 15 | 110,917,641 |
| Clean-continuation control | 456 | 0 | 8 | 0.9385 | 15 | 110,917,641 |
| Aug-CE control (no RL) | 42 | 2 | 10 | 0.9435 | 31 | 110,917,641 |
| Aug-CE control (no RL) | 123 | 10 | 18 | 0.9368 | 31 | 110,917,641 |
| Aug-CE control (no RL) | 456 | 14 | 20 | 0.9385 | 32 | 110,917,641 |
| RL-BanglaBERT (proposed) | 42 | 12 | 20 | 0.9435 | 82 | 110,917,641 |
| RL-BanglaBERT (proposed) | 123 | 6 | 14 | 0.9368 | 76 | 110,917,641 |
| RL-BanglaBERT (proposed) | 456 | 19 | 20 | 0.9385 | 75 | 110,917,641 |
| RL w/o KL | 42 | 0 | 8 | 0.9435 | 67 | 110,917,641 |
| RL w/o KL | 123 | 3 | 11 | 0.9368 | 63 | 110,917,641 |
| RL w/o KL | 456 | 0 | 8 | 0.9385 | 62 | 110,917,641 |
| RL, PPO only (no CE) | 42 | 0 | 8 | 0.9435 | 127 | 110,917,641 |
| RL, PPO only (no CE) | 123 | 0 | 8 | 0.9368 | 122 | 110,917,641 |
| RL, PPO only (no CE) | 456 | 0 | 8 | 0.9385 | 121 | 110,917,641 |
| RL w/o LayerNorm | 42 | 6 | 14 | 0.9402 | 82 | 110,916,105 |
| RL w/o LayerNorm | 123 | 3 | 11 | 0.9352 | 77 | 110,916,105 |
| RL w/o LayerNorm | 456 | 18 | 20 | 0.9368 | 80 | 110,916,105 |
| BanglaBERT w/o LayerNorm | 42 | 6 | 10 | — | 17 | 110,620,424 |
| BanglaBERT w/o LayerNorm | 123 | 8 | 10 | — | 17 | 110,620,424 |
| BanglaBERT w/o LayerNorm | 456 | 10 | 10 | — | 17 | 110,620,424 |
| Bangla-BERT (Sarker) | 42 | 8 | 10 | — | 24 | 164,991,752 |
| Bangla-BERT (Sarker) | 123 | 8 | 10 | — | 24 | 164,991,752 |
| Bangla-BERT (Sarker) | 456 | 9 | 10 | — | 24 | 164,991,752 |
| Aug-CE on Bangla-BERT (Sarker) | 42 | 4 | 12 | 0.9302 | 52 | 165,287,433 |
| Aug-CE on Bangla-BERT (Sarker) | 123 | 9 | 17 | 0.9302 | 48 | 165,287,433 |
| Aug-CE on Bangla-BERT (Sarker) | 456 | 11 | 19 | 0.9319 | 47 | 165,287,433 |
| RL on Bangla-BERT (Sarker) | 42 | 3 | 11 | 0.9302 | 128 | 165,287,433 |
| RL on Bangla-BERT (Sarker) | 123 | 18 | 20 | 0.9302 | 124 | 165,287,433 |
| RL on Bangla-BERT (Sarker) | 456 | 11 | 19 | 0.9319 | 130 | 165,287,433 |

## Table G. RL-BanglaBERT convergence (seed 42, every epoch, logged)
| epoch | ce_loss | ppo_loss | kl | ppo_kl | ppo_clip_frac | ppo_reward_mean | val_clean_joint_acc | val_adv_joint_acc | selection_score | meets_floor | saved |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | nan | nan | nan | nan | nan | nan | 0.9535 | 0.9464 | 0.9500 | True | True |
| 1 | 0.2413 | 1.2867 | 0.0950 | 0.0277 | 0.0559 | 3.5541 | 0.9385 | 0.9362 | 0.9373 | False | False |
| 2 | 0.1366 | 0.0861 | 0.0434 | 0.0149 | 0.0232 | 3.6749 | 0.9485 | 0.9446 | 0.9466 | True | False |
| 3 | 0.0869 | 0.0526 | 0.0222 | 0.0152 | 0.0184 | 3.6982 | 0.9502 | 0.9420 | 0.9461 | True | False |
| 4 | 0.0657 | 0.0416 | 0.0163 | 0.0153 | 0.0138 | 3.7093 | 0.9452 | 0.9437 | 0.9445 | True | False |
| 5 | 0.0572 | 0.0300 | 0.0091 | 0.0150 | 0.0112 | 3.7210 | 0.9319 | 0.9290 | 0.9305 | False | False |
| 6 | 0.0463 | 0.0395 | 0.0100 | 0.0208 | 0.0119 | 3.7139 | 0.9502 | 0.9433 | 0.9467 | True | False |
| 7 | 0.0415 | 0.0285 | 0.0074 | 0.0164 | 0.0080 | 3.7230 | 0.9535 | 0.9469 | 0.9502 | True | True |
| 8 | 0.0571 | 0.0291 | 0.0091 | 0.0170 | 0.0131 | 3.7219 | 0.9468 | 0.9411 | 0.9440 | True | False |
| 9 | 0.0355 | 0.0225 | 0.0100 | 0.0221 | 0.0098 | 3.7276 | 0.9435 | 0.9424 | 0.9430 | True | False |
| 10 | 0.0366 | 0.0239 | 0.0091 | 0.0195 | 0.0085 | 3.7280 | 0.9452 | 0.9433 | 0.9442 | True | False |
| 11 | 0.0316 | 0.0226 | 0.0104 | 0.0219 | 0.0081 | 3.7290 | 0.9435 | 0.9424 | 0.9430 | True | False |
| 12 | 0.0256 | 0.0153 | 0.0085 | 0.0179 | 0.0078 | 3.7351 | 0.9518 | 0.9504 | 0.9511 | True | True |
| 13 | 0.0240 | 0.0155 | 0.0070 | 0.0182 | 0.0047 | 3.7353 | 0.9452 | 0.9388 | 0.9420 | True | False |
| 14 | 0.0177 | 0.0214 | 0.0125 | 0.0183 | 0.0067 | 3.7299 | 0.9419 | 0.9362 | 0.9390 | False | False |
| 15 | 0.0217 | 0.0124 | 0.0100 | 0.0253 | 0.0031 | 3.7386 | 0.9502 | 0.9455 | 0.9479 | True | False |
| 16 | 0.0260 | 0.0137 | 0.0097 | 0.0183 | 0.0041 | 3.7374 | 0.9419 | 0.9357 | 0.9388 | False | False |
| 17 | 0.0181 | 0.0169 | 0.0098 | 0.0180 | 0.0051 | 3.7344 | 0.9452 | 0.9393 | 0.9422 | True | False |
| 18 | 0.0161 | 0.0208 | 0.0094 | 0.0193 | 0.0054 | 3.7314 | 0.9551 | 0.9451 | 0.9501 | True | False |
| 19 | 0.0160 | 0.0202 | 0.0093 | 0.0180 | 0.0069 | 3.7311 | 0.9435 | 0.9442 | 0.9439 | True | False |
| 20 | 0.0144 | 0.0151 | 0.0089 | 0.0206 | 0.0054 | 3.7362 | 0.9468 | 0.9437 | 0.9453 | True | False |

## Table H. Baseline convergence (seed 42, every epoch, logged)
| epoch | train_loss | train_joint_acc | val_joint_acc | saved |
|---|---|---|---|---|
| 1 | 2.5356 | 0.1692 | 0.5000 | True |
| 2 | 1.1206 | 0.6900 | 0.8472 | True |
| 3 | 0.3890 | 0.9212 | 0.9319 | True |
| 4 | 0.2013 | 0.9613 | 0.9452 | True |
| 5 | 0.1264 | 0.9755 | 0.9402 | False |
| 6 | 0.1044 | 0.9759 | 0.9485 | True |
| 7 | 0.0777 | 0.9826 | 0.9468 | False |
| 8 | 0.0703 | 0.9858 | 0.9485 | False |
| 9 | 0.0544 | 0.9879 | 0.9535 | True |
| 10 | 0.0485 | 0.9901 | 0.9518 | False |

Mean training time per epoch: RL-BanglaBERT 78s vs baseline 17s (ratio 4.64).
