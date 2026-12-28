"""Step 11 (round 2). One look at the test targets for the final VAE-GAN.

In the names below, "version1" is the model after round 1 and "version2" the final model, after round 2.

Decided before this run, from the validation results alone:
- Step 10's rule picked "relabel_noadv" (ranked 94 %, raw 81 %). It has no GAN part and its designs differ less from each
  other. The project is about a VAE-GAN, so the final model is "relabel": the same recipe WITH the GAN part (92 %, 77 %).
  The one without is tested beside it, as its ablation.
- The model after round 2 replaces the one after round 1 only if its hit rate for the three best designs on the 60 test targets is higher and the
  95 % interval of the difference (over targets, mean of three training runs) excludes 0.
"version1_newjudges" shows how much the retrained ranking networks do alone. The ablations of round 1 also get their
second and third training run here. Writes results/v2/test_checks.csv and test.json.
"""
import json
import sys

import numpy as np
import pandas as pd
import torch

import xfoil
from config import LATENT, N_GUIDE, N_RANK, RESULTS, SEED
from design import design, rank
from geometry import is_valid, rms_distance
from models import condition, load_data, load_generator, load_surrogates

out = RESULTS / "v2"
if (out / "test_checks.csv").exists() and "--again" not in sys.argv:
    sys.exit("the test targets were already used for the final model; add --again only to repeat the same test")
METHODS = {               # name: (generator, which ranking networks)
    "version1": ("full", "old"), "version1_newjudges": ("full", "new"), "version2": ("relabel", "new"),
    "version2_noadv": ("relabel_noadv", "new"), "version2_unguided": ("relabel", "new"),
    "noadv": ("noadv", "old"), "noconsist": ("noconsist", "old")}
T = {"typical": pd.read_csv(RESULTS / "test_targets.csv")[["cl", "cd", "alpha", "re"]].to_numpy(),
     "hard": pd.read_csv(RESULTS / "gap_checks.csv").drop_duplicates("target").sort_values("target")[["cl", "cd", "alpha", "re"]].to_numpy()}
ids = range(N_GUIDE, N_GUIDE + N_RANK)
judges = {"old": load_surrogates(ids), "new": load_surrogates([f"v2_{i}" for i in ids])}
d = load_data(); train = d["row_cond"][d["row_split"] == "train"]; rng = np.random.default_rng(SEED)
Ytr = d["Y"][d["split"] == "train"]
runs, meta, shape = [], [], []
for name, (net, who) in METHODS.items():
    for s in (0, 1, 2):
        g = load_generator(f"{net}_s{s}")
        for kind, targets in T.items():
            for t, (cl, cd, al, re) in enumerate(targets):
                seed = t + 1000 * (kind == "hard")
                if name == "version2_unguided":        # the same generator given random conditions, then the same filter and ranking
                    c = torch.tensor(condition(*train[rng.choice(len(train), 200)].T))
                    with torch.no_grad():
                        V = g.decode(torch.randn(200, LATENT, generator=torch.Generator().manual_seed(seed)), c).numpy()
                    V = V[is_valid(V)]; o, p, _ = rank(V, cl, cd, al, re, judges[who]); stages = [("ranked", V[o[:3]], p[o[:3]])]
                else:
                    r = design(g, judges[who], cl, cd, al, re, top=3, seed=seed); V = r["candidates"][r["valid"]]
                    stages = [("ranked", r["shapes"], r["pred"]), ("raw", V[:3], [(np.nan, np.nan)] * 3)]
                    if kind == "typical":
                        shape.append((name, s, r["valid"].mean(), rms_distance(V, V)[np.triu_indices(len(V), 1)].mean(), np.median(rms_distance(V, Ytr).min(1))))
                    if name == "version1_newjudges":
                        stages.pop()                   # same raw shapes as version1
                for stage, S, P in stages:
                    for k, (y, p) in enumerate(zip(S, P)):
                        runs.append((y, al, re)); meta.append((name, s, kind, stage, t, k, cl, cd, *p))
print(len(runs), "XFOIL checks", flush=True)
res = []
for i in range(0, len(runs), 400):
    res += xfoil.points(runs[i:i + 400]); print(len(res), flush=True)
x = pd.DataFrame([(*m, *(r or (np.nan, np.nan))) for m, r in zip(meta, res)],
                 columns=["method", "seed", "kind", "stage", "target", "k", "cl", "cd", "cl_net", "cd_net", "cl_xfoil", "cd_xfoil"])
x["hit"] = ((x.cl_xfoil - x.cl).abs() <= 0.05) & ((x.cd_xfoil / x.cd - 1).abs() <= 0.10)
x.to_csv(out / "test_checks.csv", index=False)
rng = np.random.default_rng(SEED)
report = {"shapes": pd.DataFrame(shape, columns=["method", "seed", "valid", "diversity", "novelty"]).groupby("method")[["valid", "diversity", "novelty"]].mean().to_dict("index")}
for (kind, stage), q in x.groupby(["kind", "stage"]):
    n = len(T[kind]); boot = rng.integers(0, n, (4000, n))
    h = q.groupby(["method", "target"]).hit.mean().unstack(0).reindex(range(n), fill_value=0.0)
    any3 = q.groupby(["method", "seed", "target"]).hit.max().groupby(["method", "target"]).mean().unstack(0)
    for m in h:
        diff = (h[m] - h["version1"]).to_numpy()
        report[f"{kind}/{stage}/{m}"] = dict(hit_rate=h[m].mean(), any_of_3=any3[m].mean(),
            by_seed=q[q.method == m].groupby("seed").hit.mean().tolist(),
            minus_version1=[diff.mean(), *np.percentile(diff[boot].mean(1), [2.5, 97.5])])
better = report["typical/ranked/version2"]["minus_version1"]
report["replace_version1"] = bool(better[1] > 0)
(out / "test.json").write_text(json.dumps(report, indent=2, default=float)); print(json.dumps(report, indent=1, default=float))
