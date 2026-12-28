"""Step 1. Turn the airfoil outlines of the benchmark reproduction and the XFOIL labels into one clean file.

Reads   BENCHMARK_DIR/data/repaneled/*.dat            201-point outlines
        data/xfoil_labels.csv                   name, Re, alpha, Cl, Cd
Each label was solved two or three ways and kept only where the answers agree: see labels/solve_labels.py and
labels/settle_labels.py. The first set, one sweep up from -5 degrees, sometimes held far too little drag.
Writes  data/dataset.npz                        everything the later steps need
        results/data_report.json
"""
import json

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

from config import DATA, BENCHMARK_DIR, NEAR_DUPLICATE_RMS, RESULTS, SEED, laminar_plate_cd
from geometry import S, fit_cst, level, read_dat, rms_distance, split_surfaces

rows = pd.read_csv(DATA / "xfoil_labels.csv", dtype={"name": str})
rows = rows.rename(columns={"name": "airfoil", "Cl": "cl", "Cd": "cd", "Re": "re"})
report = {"rows_in": len(rows), "airfoils_in": int(rows.airfoil.nunique())}

# 1. drop drag values below the laminar flat-plate limit (false XFOIL convergence)
bad = rows.cd < laminar_plate_cd(rows.re)
report["rows_impossible_drag"] = int(bad.sum())
report["airfoils_with_impossible_drag"] = int(rows[bad].airfoil.nunique())
rows = rows[~bad]

# 2. shapes on the common grid; drop the few that CST cannot represent
names = np.array(sorted(rows.airfoil.astype(str).unique()))
Y = np.array([split_surfaces(read_dat(BENCHMARK_DIR / f"data/repaneled/{n}.dat")) for n in names])
K = fit_cst(Y)
err = np.sqrt(((K @ S.T - Y) ** 2).mean(1))
keep = err < 0.001
report |= {"cst_rms_median": float(np.median(err)), "airfoils_dropped_cst_misfit": int((~keep).sum())}
names, Y, K = names[keep], Y[keep], K[keep]

# 3. leak-free split: near-duplicates are chained into families; a family is never divided
#    (compared as stored, and again with both tails turned to height 0, which finds rotated copies)
near = np.minimum(rms_distance(Y, Y), rms_distance(level(Y), level(Y)))
_, family = connected_components(near < NEAR_DUPLICATE_RMS)
rng = np.random.default_rng(SEED)
order = rng.permutation(family.max() + 1)
size = np.bincount(family)
if "n0012" in names:                                 # NACA0012 under its UIUC name: force it into test
    f12 = family[list(names).index("n0012")]
    order = np.r_[f12, order[order != f12]]
split_of_family, count = {}, {"test": 0, "val": 0}
for f in order:
    s = next((s for s in ("test", "val") if count[s] + size[f] <= 0.1 * len(names)), "train")
    if s != "train":
        count[s] += size[f]
    split_of_family[f] = s
split = np.array([split_of_family[f] for f in family])

rows = rows[rows.airfoil.isin(names)]
idx = rows.airfoil.map({n: i for i, n in enumerate(names)}).to_numpy()
np.savez_compressed(DATA / "dataset.npz", names=names, Y=Y.astype(np.float32), K=K.astype(np.float32),
                    split=split, family=family, row_airfoil=idx,
                    row_cond=rows[["cl", "cd", "alpha", "re"]].to_numpy(np.float32))
tr, te = Y[split == "train"], Y[split == "test"]
report |= {"families": int(family.max() + 1), "largest_family": int(size.max()),
           "airfoils": {s: int((split == s).sum()) for s in ("train", "val", "test")},
           "rows": {s: int((split[idx] == s).sum()) for s in ("train", "val", "test")},
           "closest_train_test_rms": float(rms_distance(te, tr).min()),
           "closest_train_test_rms_levelled": float(rms_distance(level(te), level(tr)).min())}
(RESULTS / "data_report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
