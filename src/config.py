"""Paths and constants shared by every script."""
import os
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
DATA, MODELS, RESULTS, FIGURES = (ROOT / d for d in ("data", "models", "results", "figures"))
for _p in (DATA, MODELS, RESULTS, FIGURES):
    _p.mkdir(exist_ok=True)

# Airfoil outlines prepared while reproducing the benchmark paper (Berger et al., 2026). Not needed: their result is in
# data/dataset.npz. Only 01_prepare_data.py, 04c_old_filter.py and 08_guide_figures.py read this folder.
BENCHMARK_DIR = Path(os.environ.get("BENCHMARK_DIR") or ROOT.parent / "my_work")

SEED = 42
NS = 101                       # points per surface
CST_ORDER = 8                  # Bernstein order per surface
LATENT = 16
NEAR_DUPLICATE_RMS = 0.0015    # airfoils closer than this (in chords) always share a split
# Training has two rounds: 1 = real airfoils, 2 = real airfoils plus generated ones marked by XFOIL (files with "v2" or "relabel").
# Saved networks after each round: (generator, ranking networks). Round 2 is the final model.
ROUNDS = {1: ("full_s0", ("2", "3", "4")), 2: ("relabel_s0", ("v2_2", "v2_3", "v2_4"))}
N_GUIDE, N_RANK = 2, 3         # surrogates used in training / used only for ranking
XFOIL_TIMEOUT_S = 15          # a normal sweep takes under 1 s; anything this long is a hang


def laminar_plate_cd(re):
    """Friction drag of a two-sided laminar flat plate (Blasius). No airfoil can be lower."""
    return 2 * 1.328 / re ** 0.5
