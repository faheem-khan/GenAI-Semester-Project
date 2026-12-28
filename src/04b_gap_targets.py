"""Step 4b. The harder question: targets that NO training airfoil meets.

From the held-out test airfoils, keep operating points (alpha 0..10) where not one training
airfoil lies within 0.05 in Cl and 10 % in Cd at the same alpha and Re, one per family.
A real airfoil reaches each target, so it is possible, but looking one up in the library
scores zero by definition. A wrong label can look exactly like a hard target, so each one is checked again:
its own airfoil must reach it when solved again, and none of the training airfoils close to it may.
Writes results/gap_checks.csv and results/gap_summary.json.
"""
import json

import numpy as np
import pandas as pd
import torch

import xfoil
from config import LATENT, N_GUIDE, N_RANK, RESULTS, SEED
from design import design, rank, target_miss
from geometry import is_valid
from models import condition, load_data, load_generator, load_surrogates

d = load_data(); c, air = d["row_cond"], d["row_airfoil"]
train = d["row_split"] == "train"
rng = np.random.default_rng(SEED)
gap, closest = [], {}
for i in np.flatnonzero((d["row_split"] == "test") & (c[:, 2] >= 0) & (c[:, 2] <= 10)):
    u = c[train & (c[:, 2] == c[i, 2]) & (c[:, 3] == c[i, 3]), :2]
    if not ((abs(u[:, 0] - c[i, 0]) <= 0.05) & (abs(u[:, 1] / c[i, 1] - 1) <= 0.10)).any():
        gap.append(i); closest[i] = u[np.argmin(target_miss(u, *c[i, :2]))]
near = lambda r, i, dl, dd: r is not None and abs(r[0] - c[i, 0]) <= dl and abs(r[1] / c[i, 1] - 1) <= dd
n_all = len(gap)
gap = [i for i, r in zip(gap, xfoil.points([(d["Y"][air[i]], c[i, 2], c[i, 3]) for i in gap])) if near(r, i, 0.05, 0.10)]
n_reached = len(gap)
rivals = [(i, j) for i in gap for j in np.flatnonzero(train & (c[:, 2] == c[i, 2]) & (c[:, 3] == c[i, 3])) if near(c[j], i, 0.08, 0.25)]
met = {i for (i, _), r in zip(rivals, xfoil.points([(d["Y"][air[j]], c[j, 2], c[j, 3]) for _, j in rivals])) if near(r, i, 0.05, 0.10)}
gap = [i for i in gap if i not in met]
n_ok = len(gap)
print(n_all, "candidate rows,", n_reached, "reached again by their own airfoil,", n_ok, "of those out of reach of", len(rivals), "nearby library airfoils")
gap = rng.permutation(gap)
_, first = np.unique(d["family"][air[gap]], return_index=True)
gap = gap[np.sort(first)]
print(len(gap), "gap targets")

sur, jobs, rows = load_surrogates(range(N_GUIDE, N_GUIDE + N_RANK)), [], []
for m in ("full_s0", "full_s1", "full_s2", "unguided"):
    g = load_generator("full_s0" if m == "unguided" else m)
    for t, i in enumerate(gap):
        if m == "unguided":
            cc = torch.tensor(condition(*c[rng.choice(np.flatnonzero(train), 200)].T))
            with torch.no_grad():
                V = g.decode(torch.randn(200, LATENT, generator=torch.Generator().manual_seed(1000 + t)), cc).numpy()
            V = V[is_valid(V)]; o, p, _ = rank(V, *c[i], sur); shapes, pred = V[o[:3]], p[o[:3]]
        else:
            r = design(g, sur, *c[i], top=3, seed=1000 + t); shapes, pred = r["shapes"], r["pred"]
        for k, (y, p) in enumerate(zip(shapes, pred)):
            jobs.append((y, c[i, 2], c[i, 3])); rows.append((m, t, k, *c[i], *p))
res = xfoil.points(jobs)
x = pd.DataFrame([(*r, *(v or (np.nan, np.nan))) for r, v in zip(rows, res)],
                 columns=["method", "target", "k", "cl", "cd", "alpha", "re", "cl_mlp", "cd_mlp", "cl_xfoil", "cd_xfoil"])
x["dcl"], x["dcd"] = (x.cl_xfoil - x.cl).abs(), (x.cd_xfoil / x.cd - 1).abs()
x["hit"] = (x.dcl <= 0.05) & (x.dcd <= 0.10)
x.to_csv(RESULTS / "gap_checks.csv", index=False)
boot = rng.integers(0, len(gap), (2000, len(gap)))
s = {"n_targets": len(gap), "candidate_rows": n_all, "reached_again": n_reached, "confirmed_rows": n_ok, "library_airfoils_rechecked": len(rivals)}
for m, q in x.groupby("method"):
    a = q.groupby("target").hit.max().reindex(range(len(gap)), fill_value=False).to_numpy(float)
    s[m] = dict(hit_rate=float(q.hit.mean()), any_of_3_hits=[a.mean(), *np.percentile(a[boot].mean(1), [2.5, 97.5])],
                converged=float(q.cl_xfoil.notna().mean()), cl_median=float(q.dcl.median()), cd_median_pct=float(100 * q.dcd.median()))
u = np.array([closest[i] for i in gap]); t = c[gap]
s["lookup"] = dict(hit_rate=0.0, any_of_3_hits=[0, 0, 0], cl_median=float(np.median(abs(u[:, 0] - t[:, 0]))),
                   cd_median_pct=float(100 * np.median(abs(u[:, 1] / t[:, 1] - 1))))
(RESULTS / "gap_summary.json").write_text(json.dumps(s, indent=2)); print(json.dumps(s, indent=1))
