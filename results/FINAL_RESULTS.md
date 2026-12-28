# Results of the final model

Written by `src/12_report_version2.py`. Every number is the mean of three training runs. Hit = XFOIL within 0.05 Cl and 10 % Cd.

**How it was trained.** Round 1: all networks learn from real airfoils. Round 2: XFOIL solved about 9,700 shapes drawn by the model for *training* targets
(`09`), and the judge networks were trained again with them (`02 --extra`), and so was the generator (`03 --guides --extra`).

## 1. Choice on 60 validation targets

| Recipe | Best 3 designs | Before ranking | Valid | Spread |
|---|---|---|---|---|
| After round 1 | 85 % | 70 % | 95 % | 0.0107 |
| Round 1 generator, final ranking networks | 94 % |  | 95 % | 0.0107 |
| Generator trained with the retrained networks | 91 % | 76 % | 95 % | 0.0107 |
| **+ learns from the labelled generated shapes (final model)** | 92 % | 77 % | 95 % | 0.0102 |
| the same without the GAN loss | 94 % | 81 % | 94 % | 0.0079 |
| the same with a stronger, projection critic | 92 % | 56 % | 92 % | 0.0120 |

The rule set beforehand (highest mean of the two hit rates) picks the recipe without the GAN loss. This project is about a VAE-GAN, and
the designs of that recipe differ less from each other, so the recipe *with* the GAN loss became the final model. This was decided before the test targets were used.

## 2. The 60 test targets, used once

| Method | Best 3 designs | At least 1 of 3 | Before ranking | Best 3, minus round 1, in points (95 % interval) |
|---|---|---|---|---|
| After round 1 | 84 % | 96 % | 67 % |  |
| Round 1 generator, final ranking networks | 90 % | 97 % |  | +7 (+2 to +11) |
| **Final model** | 93 % | 99 % | 75 % | +9 (+5 to +14) |
| Final model without the adversarial (GAN) loss | 89 % | 96 % | 77 % | +5 (0 to +12) |
| Unguided sampling | 67 % | 83 % |  | -17 (-24 to -10) |
| Round 1 without the target-consistency loss | 79 % | 94 % | 44 % | -5 (-10 to -1) |
| Round 1 without the adversarial (GAN) loss | 76 % | 86 % | 69 % | -7 (-14 to -2) |
| Library lookup | 91 % | 98 % | | +7 (+1 to +13) |

| Final model compared with | Best 3 designs, in points (95 % interval) |
|---|---|
| its own unguided sampling | +26 (+20 to +34) |
| itself without the GAN loss | +4 (+1 to +8) |
| the round 1 generator with the final ranking networks | +3 (0 to +6) |
| library lookup | +3 (-1 to +7) |

| Model after round 1 (three runs each) compared with | Best 3 designs | Before ranking |
|---|---|---|
| without the target-consistency loss | +5 (0 to +10) | +23 (+18 to +29) |
| without the GAN loss | +7 (+1 to +13) | -2 (-8 to +4) |

An interval that touches 0 means that the difference is not established. The intervals cover the choice of targets, not the luck of training.

| Runs | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| After round 1 | 84 % | 85 % | 82 % |
| Round 1 generator, final ranking networks | 93 % | 92 % | 87 % |
| **Final model** | 94 % | 93 % | 92 % |
| Final model without the adversarial (GAN) loss | 91 % | 89 % | 87 % |
| Unguided sampling | 66 % | 69 % | 66 % |
| Round 1 without the target-consistency loss | 78 % | 81 % | 78 % |
| Round 1 without the adversarial (GAN) loss | 78 % | 75 % | 77 % |

## 3. The 13 hard targets that no training airfoil meets

| Method | Best 3 designs | At least 1 of 3 |
|---|---|---|
| After round 1 | 18 % | 28 % |
| Round 1 generator, final ranking networks | 23 % | 41 % |
| **Final model** | 24 % | 44 % |
| Final model without the adversarial (GAN) loss | 24 % | 33 % |
| Unguided sampling | 3 % | 8 % |
| Round 1 without the target-consistency loss | 21 % | 36 % |
| Round 1 without the adversarial (GAN) loss | 18 % | 31 % |

Final model minus the model after round 1, at least 1 of 3: +15 (+3 to +31) points; minus its unguided sampling: +36 (+15 to +59).

## 4. Shapes for the 60 test targets

| Method | Valid before filter | Spread between designs | Median distance to nearest training airfoil |
|---|---|---|---|
| After round 1 | 94.1 % | 0.0113 | 0.0030 |
| **Final model** | 93.9 % | 0.0109 | 0.0030 |
| Final model without the adversarial (GAN) loss | 93.4 % | 0.0083 | 0.0027 |
| Round 1 without the target-consistency loss | 94.6 % | 0.0114 | 0.0029 |
| Round 1 without the adversarial (GAN) loss | 94.4 % | 0.0086 | 0.0027 |

## 5. The three ranking networks

| Networks | Real test airfoils, 0 to 10 degrees: Cl R², Cd R² | Generated shapes kept out of training: Cl RMSE, typical Cd error | Cd within 10 % |
|---|---|---|---|
| After round 1 | 0.990, 0.896 | 0.026, 2.9 % | 91 % |
| After round 2 | 0.990, 0.899 | 0.016, 1.5 % | 98 % |

## 6. Tracking error of the best 3 designs

| Method | Judge | Cl MAE / RMSE | Cd MAE / RMSE |
|---|---|---|---|
| After round 1 | networks | 0.0043 / 0.0063 | 0.00013 / 0.00022 |
| After round 1 | XFOIL | 0.0163 / 0.0243 | 0.00055 / 0.00094 |
| **Final model** | networks | 0.0042 / 0.0062 | 0.00012 / 0.00025 |
| **Final model** | XFOIL | 0.0106 / 0.0161 | 0.00038 / 0.00071 |
