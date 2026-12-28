# Airfoils on request with a conditional VAE-GAN

CSE848 Generative AI, semester project.

Ask for a lift coefficient (Cl) and a drag coefficient (Cd) at one angle of attack and Reynolds number.
A conditional VAE-GAN draws 200 new airfoils, a geometry filter removes invalid ones, and an ensemble of MLPs ranks the rest.
XFOIL, a separate physics solver, checks the result.

**Main result:** on 60 held-out targets, **93 %** of the ranked designs land within 0.05 in Cl and 10 % in Cd according to XFOIL
(mean of three training runs: 94, 93 and 92 %). Every number is in `results/FINAL_RESULTS.md`.

## Check it in a few minutes

**Windows:** install [Python](https://www.python.org/downloads/) 3.10 or newer (tick "Add python.exe to PATH"), download this
repository (green button "Code", then "Download ZIP"), unzip it, and double-click **`START_HERE.bat`**. XFOIL is included for Windows. The first time, it also installs the packages into
a private folder: about 12 minutes on a Windows laptop, and about 1.2 GB. Progress bars with a clock show that it is working.

**Linux, WSL or macOS:**

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
sudo apt install xfoil && gcc -shared -fPIC -o src/nofpe.so src/nofpe.c     # Linux or WSL
cd src && python quick_check.py
```

The menu offers a **short check** (choice 1, about 4 minutes) and the **full training** from zero (choice 3, 2 to 7 hours), as well as the demo page and the tests.
On Linux, WSL or macOS, `python src/start.py` opens the same menu.

On Linux, `pip install torch --index-url https://download.pytorch.org/whl/cpu` before the second line avoids a download of several GB. No GPU is needed.

The short check has two parts:

| Part | What it does | Expected |
|---|---|---|
| A. The saved final model | Draws and ranks designs for the 60 test targets again, and asks XFOIL what they really do | 94 % for training run 1 (`--all-runs` checks all three) |
| B. A small model, trained from zero | 3 prediction networks for 12 of 60 epochs and one generator for 1,500 of 9,000 steps, then the same test | 81 to 86 % in our runs; it has a fraction of the training, so it is weaker |

Measured time: **about 1.5 minutes** on 4 CPU cores under Linux, without the installation. On a Windows laptop it took **under 4 minutes**. It changes no saved result: its files go to `results/quick/`.
Without XFOIL it still runs, but part A then uses the saved XFOIL answers, and part B is judged only by the networks, which is not proof.

`python -m pytest tests` in the project folder runs the 12 automatic tests (under a minute).

## See it work

* **Demo page:** open `demo/airfoil_demo.html` in a browser. No installation, no internet.
* **Demo page with a Cl, Cd and Cm table from XFOIL:** double-click `airfoil_table.bat`, or run `python src/airfoil_table.py`. Keep its window open meanwhile.
* **Live demo:** double-click `live_demo.bat`, or run `python src/live_demo.py`. Add `--train` to train a small generator as well.
* **Command line:** `python src/design.py --cl 0.8 --cd 0.010 --alpha 4 --re 500000 --top 5 --xfoil`. Shapes, a table and a picture go to `designs/`.

## What is in the repository

| Folder | Contents |
|---|---|
| `src/` | all code; the numbers in the file names give the order |
| `data/` | the dataset: 1,892 airfoils with 101,400 XFOIL results, and 9,731 shapes drawn by the model with their XFOIL results |
| `models/` | all trained networks |
| `results/`, `figures/` | every saved result and picture |
| `labels/` | the scripts that made the XFOIL results |
| `demo/`, `tests/` | demo page, automatic tests |
| `xfoil/` | XFOIL 6.99 for Windows, with its source code and licence |

## Results in short, and their limits

* Unguided sampling with the same networks reaches 67 %. Looking up the closest existing airfoil reaches 91 %, which is level: the difference could be chance.
* On 13 targets that no library airfoil meets, at least one of three designs succeeds for 44 %, against 8 % for unguided sampling. 13 is a small number.
* All targets are points where XFOIL runs from different starting angles agreed, so the hardest cases for XFOIL are not tested. XFOIL is itself a model, not a wind tunnel.
* Training has two rounds. In round 1 all networks learn from real airfoils. Then the model draws about 9,700 airfoils for training targets, XFOIL marks
  them, and in round 2 all networks are trained again on both ("active learning"). This raised the hit rate from 84 to 93 %. Files with `v2` or `relabel` in the
  name belong to round 2. `results/RESULTS.md` holds the tables after round 1.
* The very first labels had drag values that were sometimes far too low. Results from before that correction are kept in `results/before_correction/`.

## Train everything from the start

Choose 3 in the menu, or run `python src/full_run.py`. It trains every network from zero in a separate folder, `full_run/`, so the saved models and results
stay as they are. At the end it compares the new hit rate with the saved one. It needs XFOIL.

Round 1 takes about 35 minutes and round 2 about 90 minutes on 4 CPU cores under Linux, without a GPU. A Windows laptop needed 65 to 100 minutes for round 1.
Round 2 has not been timed on a laptop; 4 to 7 hours for everything is an estimate. A new training gives slightly different numbers: a repeat of round 1 on
another computer reached 87 % instead of 84 %. Round 2 was trained once, with three random seeds.

The steps can also be run one by one with the commands below. These do replace the saved files. On Windows, use `..\.venv\Scripts\python.exe` instead of `python`.

Step 1 is already done: its result is `data/dataset.npz`. To repeat it, set `BENCHMARK_DIR` to a folder with the airfoil outlines.

| Step | Command (inside `src/`) | Reads | Writes |
|---|---|---|---|
| 0 | `python labels/solve_labels.py`, `labels/settle_labels.py` (already done, over an hour) | airfoil outlines | the values in `data/xfoil_labels.csv` |
| 1 | `python 01_prepare_data.py` (already done) | `data/xfoil_labels.csv`, outlines in the outlines folder | `data/dataset.npz`, `results/data_report.json` |
| 2 | `python 02_train_surrogate.py --id 0` (repeat for 1, 2, 3, 4) | `data/dataset.npz` | `models/surrogate_*.pt` |
| 2b | `python 02b_tune.py` | data, surrogates | `results/tuning/` with the chosen loss weights |
| 3 | `python 03_train_generator.py` (also `--seed 1`, `--seed 2`, `--name noconsist --cons 0`, `--name noadv --adv 0`) | data, surrogates 0 and 1, `results/tuning/choice.json` | `models/cvaegan_*.pt` |
| 4 | `python 04_generate_and_check.py`, then `python 04b_gap_targets.py` | all models | `results/xfoil_checks.csv`, `gap_checks.csv` |
| 4c | `python 04c_old_filter.py` (optional, needs `pip install aerosandbox` and `BENCHMARK_DIR`) | generator | `results/old_filter.json` |
| 5 | `python 05_evaluate.py` | saved checks | `results/metrics.json` |
| 6 | `python 06_figures_and_report.py` | saved results | `figures/`, `results/RESULTS.md` |
| 7 | `python 07_build_demo.py --round 1` | models, `demo/template.html` | `demo/airfoil_demo_round1.html` |
| 8 | `python 08_guide_figures.py` (optional) | data, models, results | `figures/guide/` |

**Round 2 and the final test** start from the saved networks of round 1. `python run_all.py --round2` runs all of it, in about 90 minutes:

| Step | Command (inside `src/`) | What it does | Writes |
|---|---|---|---|
| 9 | `python 09_label_generated.py` | the model draws shapes for training targets, XFOIL solves them | `data/generated_labels.npz` |
| 9 | `python 02_train_surrogate.py --id 0 --extra generated_labels.npz` (repeat for 1 to 4) | trains the judge networks on real and generated shapes | `models/surrogate_v2_*.pt` |
| 10 | `python 10_compare_versions.py` | trains four recipes three times and compares them on validation targets | `models/cvaegan_relabel*.pt` and others, `results/v2/validation.json` |
| 11 | `python 11_test_version2.py` | the one test on the 60 and 13 held-out targets | `results/v2/test_checks.csv`, `test.json` |
| 12 | `python 12_report_version2.py`, `python 07_build_demo.py` | tables and demo page | `results/FINAL_RESULTS.md`, `demo/airfoil_demo.html` |
| 13 | `python 13_final_figures.py` | report figures of the final model | `figures/final_*.png` |
| 14 | `python 14_latent_check.py` | how many of the 16 z numbers the generator uses (about one) | printed only |


## data/dataset.npz

| Array | Shape | Meaning |
|---|---|---|
| `names` | 1,892 | airfoil name |
| `Y` | 1,892 x 202 | upper then lower surface height at 101 fixed x-positions, chord = 1 |
| `K` | 1,892 x 22 | the same shape as CST coefficients |
| `split`, `family` | 1,892 | train / val / test, and the near-duplicate family (never divided) |
| `row_airfoil` | 101,400 | which airfoil each XFOIL row belongs to |
| `row_cond` | 101,400 x 4 | Cl, Cd, angle of attack (deg), Reynolds number |

## Sources and disclosure

* Benchmark paper: Berger et al. (2026), Results in Engineering 29, 109504. It was reproduced first, and this project uses its setup: the same airfoil source, the angles and the Reynolds numbers.
* Airfoils: UIUC Airfoil Coordinates Database, as bundled with AeroSandbox.
* Labels: own runs of XFOIL 6.99 (Mark Drela and Harold Youngren, GNU GPL), each point solved from two or three starting angles.
