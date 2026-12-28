# Results after round 1 of the training

Written by `src/06_figures_and_report.py` from the files in `results/`. Do not edit by hand. The final model is in `FINAL_RESULTS.md`.

A **hit** is a design that XFOIL puts within 0.05 of the asked-for Cl *and* within 10 % of the asked-for Cd.
Every shape is solved from two XFOIL starting angles, with a third to settle disagreements. Shapes without an agreed answer count as misses. Brackets are 95 % intervals over the targets.

## 1. 60 typical held-out targets, judged by XFOIL

| Method | Hit rate per design | At least 1 of 3 hits | Median Cl miss | Median Cd miss | Cl MAE / RMSE | Cd MAE / RMSE | XFOIL agreed |
|---|---|---|---|---|---|---|---|
| **cVAE-GAN, seed 0 (shipped)** | 84 % (77 to 92) | 95 % (88 to 100) | 0.010 | 2.7 % | 0.016 / 0.025 | 0.00054 / 0.00088 | 94 % |
| cVAE-GAN, seed 1 | 84 % (77 to 91) | 95 % (88 to 100) | 0.011 | 2.8 % | 0.016 / 0.023 | 0.00051 / 0.00079 | 97 % |
| cVAE-GAN, seed 2 | 82 % (74 to 88) | 95 % (88 to 100) | 0.010 | 2.6 % | 0.017 / 0.025 | 0.00060 / 0.00110 | 96 % |
| without target-consistency loss | 78 % (71 to 86) | 95 % (88 to 100) | 0.012 | 4.6 % | 0.015 / 0.022 | 0.00081 / 0.00133 | 98 % |
| without adversarial loss | 77 % (67 to 86) | 85 % (75 to 93) | 0.010 | 4.1 % | 0.015 / 0.022 | 0.00081 / 0.00137 | 91 % |
| unguided sampling, same budget | 61 % (51 to 71) | 77 % (65 to 87) | 0.023 | 6.0 % | 0.040 / 0.057 | 0.00108 / 0.00172 | 96 % |
| library lookup (training airfoils) | 91 % (85 to 96) | 98 % (95 to 100) | 0.006 | 1.3 % | 0.011 / 0.019 | 0.00042 / 0.00083 | 96 % |
| the target's own airfoil, solved again (ceiling) | 97 % (92 to 100) | 97 % (92 to 100) | 0.000 | 0.2 % | 0.001 / 0.003 | 0.00010 / 0.00025 | 97 % |

Mean of the three seeds: hit rate 84 %, at least one of three 95 %. With the stored values instead of a new XFOIL run, lookup scores 97 %.

On the 27 targets whose own airfoil is at least 0.003 of the chord from every training airfoil: generator 76 %, unguided 41 %, lookup 86 %.

Difference in hit rate, mean of the three seeds minus the other method, in points (95 % interval over the targets; the other networks were trained once):

| Compared with | Difference |
|---|---|
| without target-consistency loss | +5 (-1 to +12) |
| without adversarial loss | +7 (0 to +14) |
| unguided sampling, same budget | +22 (+14 to +31) |
| library lookup (training airfoils) | -7 (-13 to -1) |

An interval that includes 0 means that the difference is not established.

Of the test airfoils, 25 % are within 0.002 of the chord of a training airfoil and 57 % within 0.003.

Targets come only from rows where the XFOIL runs agreed, so the operating points that are hardest for XFOIL are not tested.

Before ranking (first 3 valid shapes, so the conditioning alone):

| Method | Hit rate per design | At least 1 of 3 hits | Median Cl miss | Median Cd miss | Cl MAE / RMSE | Cd MAE / RMSE | XFOIL agreed |
|---|---|---|---|---|---|---|---|
| **cVAE-GAN, seed 0 (shipped)** | 71 % (61 to 79) | 87 % (78 to 95) | 0.021 | 5.6 % | 0.027 / 0.037 | 0.00086 / 0.00125 | 97 % |
| cVAE-GAN, seed 1 | 64 % (55 to 74) | 82 % (72 to 92) | 0.021 | 4.5 % | 0.029 / 0.040 | 0.00096 / 0.00153 | 97 % |
| cVAE-GAN, seed 2 | 64 % (56 to 73) | 88 % (80 to 95) | 0.022 | 5.0 % | 0.029 / 0.040 | 0.00097 / 0.00146 | 95 % |
| without target-consistency loss | 43 % (35 to 52) | 73 % (62 to 85) | 0.020 | 9.4 % | 0.029 / 0.043 | 0.00168 / 0.00251 | 92 % |
| without adversarial loss | 69 % (59 to 78) | 88 % (80 to 97) | 0.018 | 5.0 % | 0.024 / 0.034 | 0.00097 / 0.00143 | 95 % |

## 2. 13 hard targets that no training airfoil meets

| Method | Hit rate per design | At least 1 of 3 hits | Median Cl miss | Median Cd miss |
|---|---|---|---|---|
| **cVAE-GAN, seed 0 (shipped)** | 21 % | 38 % (15 to 62) | 0.044 | 11.4 % |
| cVAE-GAN, seed 1 | 13 % | 23 % (0 to 46) | 0.051 | 13.5 % |
| cVAE-GAN, seed 2 | 15 % | 23 % (0 to 46) | 0.055 | 12.2 % |
| unguided sampling, same budget | 5 % | 15 % (0 to 38) | 0.095 | 30.0 % |
| library lookup (training airfoils) | 0 % | 0 % (0 to 0) | 0.030 | 11.1 % |

Lookup scores zero here by construction: these targets were chosen because the library has no answer. Of 77 candidate rows, 63 were reached again by their own airfoil. 303 library airfoils close to those were solved again too, which left 63 rows. One is kept per airfoil family.

## 3. Target tracking measured by the surrogate, and why XFOIL is also needed

The concept note asks for the error between the requested values and the surrogate's prediction. XFOIL's answer for the same designs is beside it.

| Method, best 3 designs | Judge | Cl MAE / RMSE | Cd MAE / RMSE |
|---|---|---|---|
| **cVAE-GAN, seed 0 (shipped)** | surrogate | 0.0047 / 0.0067 | 0.00013 / 0.00020 |
| | XFOIL | 0.0163 / 0.0247 | 0.00054 / 0.00088 |
| without target-consistency loss | surrogate | 0.0072 / 0.0096 | 0.00023 / 0.00038 |
| | XFOIL | 0.0149 / 0.0218 | 0.00081 / 0.00133 |
| without adversarial loss | surrogate | 0.0044 / 0.0074 | 0.00014 / 0.00029 |
| | XFOIL | 0.0150 / 0.0223 | 0.00081 / 0.00137 |
| unguided sampling, same budget | surrogate | 0.0294 / 0.0475 | 0.00084 / 0.00145 |
| | XFOIL | 0.0400 / 0.0573 | 0.00108 / 0.00172 |

| Method, all valid shapes before ranking | Surrogate Cl MAE / RMSE | Surrogate Cd MAE / RMSE | Yield: valid and on target, per 200 drawn |
|---|---|---|---|
| **cVAE-GAN, seed 0 (shipped)** | 0.024 / 0.033 | 0.00078 / 0.00127 | 149 |
| without target-consistency loss | 0.030 / 0.046 | 0.00194 / 0.00357 | 91 |
| without adversarial loss | 0.017 / 0.025 | 0.00075 / 0.00120 | 161 |
| unguided sampling, same budget | 0.246 / 0.319 | 0.00366 / 0.00547 | 8 |

Scoring the shipped model's best designs with the surrogate alone would make them look about 3.5 (Cl) and 4.3 (Cd) times better than they are.

## 4. Geometric validity

| Shapes | Pass all rules | Self-intersection | Thickness 6 to 30 % | Closed ends | Smooth | Panel angle |
|---|---|---|---|---|---|---|
| Generated, before filtering | 93.2 % | 99.0 % | 95.7 % | 100.0 % | 97.7 % | 100.0 % |
| Generated, after filtering | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % |
| Real test airfoils (raw) | 71.4 % | 100.0 % | 96.3 % | 94.2 % | 78.3 % | 100.0 % |
| Real test airfoils (CST form) | 93.7 % | 100.0 % | 96.3 % | 100.0 % | 97.4 % | 99.5 % |

Under the earlier project's own filter, 100 % of 3,000 new shapes pass against 36 % for the earlier VAE-GAN. The main change behind this is that the new decoder outputs CST coefficients instead of free points (not isolated by an ablation).

## 5. Diversity, novelty, coverage

Distances are RMS height differences in fractions of the chord.

| Method | Spread among designs for one target | Median distance to nearest training airfoil | Near-copies (< 0.0015) | Test airfoils with a generated shape within 0.005 |
|---|---|---|---|---|
| **cVAE-GAN, seed 0 (shipped)** | 0.0113 | 0.0030 | 11 % | 79 % |
| without target-consistency loss | 0.0114 | 0.0029 | 11 % | 80 % |
| without adversarial loss | 0.0088 | 0.0027 | 14 % | 71 % |
| unguided sampling, same budget | 0.0206 | 0.0026 | 14 % | 84 % |
| the training airfoils themselves | | | | 87 % |

## 6. Surrogate accuracy on unseen test airfoils

| Model | Rows | Cl R² | Cl RMSE | Cd R² | Cd RMSE |
|---|---|---|---|---|---|
| One MLP | all angles | 0.993 | 0.048 | 0.925 | 0.0043 |
| One MLP | all angles, without pt40 | 0.993 | 0.047 | 0.940 | 0.0039 |
| One MLP | 0 to 10 degrees | 0.990 | 0.037 | 0.896 | 0.0019 |
| Three-MLP ranking ensemble | all angles | 0.994 | 0.045 | 0.938 | 0.0040 |
| Three-MLP ranking ensemble | all angles, without pt40 | 0.994 | 0.045 | 0.941 | 0.0039 |
| Three-MLP ranking ensemble | 0 to 10 degrees | 0.990 | 0.036 | 0.896 | 0.0019 |

The three MLPs disagree about the worst test airfoil, pt40 (12 % thick), 2 times as much as about a typical airfoil. The ranking subtracts points for such disagreement.

## 7. Speed (one CPU thread)

* Generate, filter and rank 200 candidates: 13 ms.
* One XFOIL check (two or three runs, see `src/xfoil.py`): 0.53 s, so checking all 200 would take about 106 s (8,465 times longer).

Figures: `figures/success_rates.png`, `asked_vs_achieved.png`, `example_designs.png`, `training_curves.png`.

## 8. Before and after the drag correction

The first version of this project used labels from one sweep that started at -5 degrees and sometimes held far too little drag. Both columns below are judged with the labels and sweep of their own version, and the targets differ, so small changes mean nothing.

| | First version | Corrected |
|---|---|---|
| Generator hit rate, ordinary targets | 75 % | 84 % |
| Generator, at least 1 of 3, ordinary | 90 % | 95 % |
| Unguided hit rate, ordinary | 44 % | 61 % |
| Library lookup hit rate, ordinary, stored values | 96 % | 97 % |
| Hard targets | 30, of which 11 were real | 13, all confirmed |
| Generator, at least 1 of 3, hard | 29 % | 28 % |
| Surrogate Cd R², 0 to 10 degrees | 0.844 | 0.896 |

The full first version of the results is in `results/before_correction/`.
