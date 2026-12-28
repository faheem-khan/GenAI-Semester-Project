# Results

Written by `src/06_figures_and_report.py` from the files in `results/`. Do not edit by hand.

A **hit** is a design that XFOIL puts within 0.05 of the asked-for Cl *and* within 10 % of the asked-for Cd.
Shapes XFOIL cannot converge count as misses. Brackets are 95 % intervals over the targets.

## 1. 60 typical held-out targets, judged by XFOIL

| Method | Hit rate per design | At least 1 of 3 hits | Median Cl miss | Median Cd miss | Cl MAE / RMSE | Cd MAE / RMSE | XFOIL converged |
|---|---|---|---|---|---|---|---|
| **cVAE-GAN, seed 0 (shipped)** | 79 % (72 to 87) | 93 % (87 to 98) | 0.014 | 3.9 % | 0.021 / 0.030 | 0.00066 / 0.00112 | 95 % |
| cVAE-GAN, seed 1 | 72 % (63 to 81) | 88 % (80 to 97) | 0.017 | 4.2 % | 0.026 / 0.037 | 0.00070 / 0.00107 | 94 % |
| cVAE-GAN, seed 2 | 74 % (65 to 83) | 88 % (80 to 95) | 0.018 | 3.8 % | 0.023 / 0.031 | 0.00064 / 0.00103 | 93 % |
| without target-consistency loss | 64 % (56 to 73) | 85 % (75 to 93) | 0.018 | 4.7 % | 0.026 / 0.036 | 0.00084 / 0.00138 | 93 % |
| without adversarial loss | 66 % (56 to 76) | 82 % (72 to 90) | 0.023 | 4.2 % | 0.031 / 0.043 | 0.00073 / 0.00114 | 95 % |
| unguided sampling, same budget | 44 % (35 to 53) | 72 % (60 to 83) | 0.029 | 7.5 % | 0.039 / 0.053 | 0.00120 / 0.00182 | 90 % |
| library lookup (training airfoils) | 96 % (91 to 99) | 98 % (95 to 100) | 0.008 | 1.4 % | 0.013 / 0.021 | 0.00042 / 0.00131 | 100 % |

Mean of the three seeds: hit rate 75 %, at least one of three 90 %.

Before ranking (first 3 valid shapes, so the conditioning alone):

| Method | Hit rate per design | At least 1 of 3 hits | Median Cl miss | Median Cd miss | Cl MAE / RMSE | Cd MAE / RMSE | XFOIL converged |
|---|---|---|---|---|---|---|---|
| **cVAE-GAN, seed 0 (shipped)** | 49 % (41 to 58) | 80 % (70 to 90) | 0.023 | 5.9 % | 0.034 / 0.046 | 0.00101 / 0.00159 | 88 % |
| cVAE-GAN, seed 1 | 49 % (41 to 56) | 83 % (73 to 92) | 0.024 | 6.2 % | 0.037 / 0.054 | 0.00115 / 0.00172 | 91 % |
| cVAE-GAN, seed 2 | 45 % (36 to 54) | 68 % (57 to 80) | 0.020 | 7.7 % | 0.032 / 0.050 | 0.00147 / 0.00335 | 90 % |
| without target-consistency loss | 30 % (23 to 37) | 58 % (45 to 70) | 0.026 | 14.0 % | 0.041 / 0.060 | 0.00214 / 0.00306 | 88 % |
| without adversarial loss | 52 % (43 to 62) | 80 % (70 to 90) | 0.023 | 5.8 % | 0.031 / 0.042 | 0.00115 / 0.00209 | 91 % |

## 2. 30 hard targets that no training airfoil meets

| Method | Hit rate per design | At least 1 of 3 hits | Median Cl miss | Median Cd miss |
|---|---|---|---|---|
| **cVAE-GAN, seed 0 (shipped)** | 19 % | 30 % (13 to 47) | 0.037 | 12.1 % |
| cVAE-GAN, seed 1 | 11 % | 27 % (10 to 43) | 0.040 | 17.8 % |
| cVAE-GAN, seed 2 | 17 % | 30 % (13 to 47) | 0.034 | 16.3 % |
| unguided sampling, same budget | 6 % | 13 % (3 to 27) | 0.094 | 34.4 % |
| library lookup (training airfoils) | 0 % | 0 % (0 to 0) | 0.050 | 13.3 % |

Lookup scores zero here by construction: these targets were chosen because the library has no answer.

## 3. Why XFOIL and not only the surrogate

For the shipped model's ranked designs the MLP reports a mean Cl miss of 0.008; XFOIL measures 0.021. For Cd it is 0.00016 against 0.00066. Scoring with the surrogate alone would make the generator look about 2.6 (Cl) and 4.1 (Cd) times better than it is.

## 4. Geometric validity

| Shapes | Pass all rules | Self-intersection | Thickness 6 to 30 % | Closed ends | Smooth | Panel angle |
|---|---|---|---|---|---|---|
| Generated, before filtering | 91.0 % | 99.5 % | 95.6 % | 100.0 % | 94.8 % | 100.0 % |
| Generated, after filtering | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % |
| Real test airfoils (raw) | 66.5 % | 100.0 % | 95.7 % | 91.4 % | 75.7 % | 100.0 % |
| Real test airfoils (CST form) | 93.0 % | 100.0 % | 95.7 % | 100.0 % | 97.3 % | 100.0 % |

Under the earlier project's own filter, 100 % of 3,000 new shapes pass against 36 % for the earlier VAE-GAN. The main change behind this is that the new decoder outputs CST coefficients instead of free points (not isolated by an ablation).

## 5. Diversity, novelty, coverage

Distances are RMS height differences in fractions of the chord.

| Method | Spread among designs for one target | Median distance to nearest training airfoil | Near-copies (< 0.0015) | Test airfoils with a generated shape within 0.005 |
|---|---|---|---|---|
| **cVAE-GAN, seed 0 (shipped)** | 0.0125 | 0.0031 | 9 % | 86 % |
| without target-consistency loss | 0.0134 | 0.0028 | 11 % | 85 % |
| without adversarial loss | 0.0101 | 0.0028 | 11 % | 82 % |
| unguided sampling, same budget | 0.0209 | 0.0027 | 13 % | 85 % |
| the training airfoils themselves | | | | 90 % |

## 6. Surrogate accuracy on unseen test airfoils

| Model | Rows | Cl R² | Cl RMSE | Cd R² | Cd RMSE |
|---|---|---|---|---|---|
| One MLP | all angles | 0.991 | 0.054 | 0.895 | 0.0062 |
| One MLP | all angles, without sc20404 | 0.991 | 0.054 | 0.911 | 0.0056 |
| One MLP | 0 to 10 degrees | 0.985 | 0.046 | 0.856 | 0.0025 |
| Three-MLP ranking ensemble | all angles | 0.991 | 0.054 | 0.612 | 0.0119 |
| Three-MLP ranking ensemble | all angles, without sc20404 | 0.992 | 0.053 | 0.915 | 0.0054 |
| Three-MLP ranking ensemble | 0 to 10 degrees | 0.987 | 0.044 | 0.844 | 0.0026 |

One 4 %-thick airfoil, sc20404, dominates the drag error. The three MLPs disagree about it 10 times more than about a typical airfoil, which is why the ranking subtracts points for disagreement.

## 7. Speed (one CPU thread)

* Generate, filter and rank 200 candidates: 20 ms.
* One XFOIL check: 0.32 s, so checking all 200 would take about 64 s (3,259 times longer).

Figures: `figures/success_rates.png`, `asked_vs_achieved.png`, `example_designs.png`, `training_curves.png`.

## 8. Known fault in the XFOIL labels, and what it does to these results

XFOIL was started at -5 degrees and stepped up. For some airfoils it locks onto a wrong solution with too little drag. The labels, the targets and the checks above all used that sweep. Step 4d repeats the checks starting at 0 degrees.

| | Checked as above | Restarted at 0 degrees |
|---|---|---|
| Ordinary targets, generator hit rate (3 seeds) | 75 % | 77 % |
| Ordinary targets, at least 1 of 3 | 90 % | 91 % |
| Ordinary targets, unguided hit rate | 44 % | 46 % |
| Ordinary targets, library lookup hit rate | 96 % | 89 % |

The ordinary results hold. The hard targets do not all hold: only 11 of 30 are confirmed by the restart (54 of 60 ordinary ones are), and 12 had stored drag more than 10 % too low. On the 11 confirmed hard targets at least 1 of 3 designs hits for 58 % (3 seeds), and none of 820 re-checked library airfoils does. 11 targets is a small sample.
