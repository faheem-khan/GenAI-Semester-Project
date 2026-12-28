"""Step 9 (round 2). Let the generators of round 1 draw shapes, and ask XFOIL what those shapes really do.

The surrogates have only seen real airfoils, so they are too optimistic about generated ones. This step makes the
missing examples: shapes drawn for TRAINING targets (some moved a little beyond the data), each solved by XFOIL at
its own angle and Reynolds number with the usual agreement rule. Test and validation targets are never used, and
shapes that are near-copies of a test or validation airfoil are dropped.
Writes data/generated_labels.npz, once, at the end (about 25 minutes on 4 cores).
"""
import argparse
import time

import numpy as np
import pandas as pd

import xfoil
from config import DATA, N_GUIDE, N_RANK, NEAR_DUPLICATE_RMS
from design import rank
from geometry import is_valid, rms_distance
from models import generate, load_data, load_generator, load_surrogates

p = argparse.ArgumentParser(); p.add_argument("--targets", type=int, default=2500); p.add_argument("--seed", type=int, default=7)
p.add_argument("--generators", nargs="+", default=["full_s0", "full_s1", "full_s2"]); p.add_argument("--rankers", nargs="+", default=["2", "3", "4"])
p.add_argument("--out", default="generated_labels.npz"); a = p.parse_args()
d, rng = load_data(), np.random.default_rng(a.seed)
c = d["row_cond"]
rows = np.flatnonzero((d["row_split"] == "train") & (c[:, 2] >= 0) & (c[:, 2] <= 10))
T = c[rng.choice(rows, a.targets, replace=False)].astype(float)
moved = rng.random(len(T)) < 0.5                       # half of the targets are pushed off the data, to probe its edge
T[moved, 0] += rng.normal(0, 0.08, moved.sum()); T[moved, 1] *= np.exp(rng.normal(-0.03, 0.10, moved.sum()))
gens, rankers = [load_generator(g) for g in a.generators], load_surrogates(a.rankers)
held = d["Y"][d["split"] != "train"]
shapes, cond, group = [], [], []
for t, tg in enumerate(T):
    V = generate(gens[t % len(gens)], *tg, 60, seed=100_000 + t); V = V[is_valid(V)]
    if len(V) < 4:
        continue
    o = rank(V, *tg, rankers)[0]
    pick = [*o[:2], *rng.choice(o[2:], 2, replace=False)]    # two favourites of the surrogates and two others
    shapes.append(V[pick]); cond += [tg] * 4; group += [t] * 4
Y, cond, group = np.concatenate(shapes).astype(np.float32), np.array(cond), np.array(group)
ok = np.concatenate([rms_distance(Y[i:i + 2000], held).min(1) >= NEAR_DUPLICATE_RMS for i in range(0, len(Y), 2000)])
print(f"{len(Y)} shapes, {(~ok).sum()} dropped as near-copies of held-out airfoils", flush=True)
Y, cond, group = Y[ok], cond[ok], group[ok]
res, t0 = [], time.time()
for i in range(0, len(Y), 400):
    res += xfoil.points([(y, q[2], q[3]) for y, q in zip(Y[i:i + 400], cond[i:i + 400])])
    print(f"{len(res)} of {len(Y)}, {time.time() - t0:.0f} s", flush=True)
got = np.array([r is not None for r in res])
np.savez_compressed(DATA / a.out, Y=Y[got], asked=cond[got].astype(np.float32), group=group[got],
                    cond=np.array([[*r, *q[2:]] for r, q in zip(res, cond) if r]).astype(np.float32))
print(f"kept {got.sum()} of {len(got)} (XFOIL runs agreed)")
