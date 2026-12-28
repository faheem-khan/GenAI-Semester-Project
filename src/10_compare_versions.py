"""Step 10 (round 2). Compare training recipes on 60 VALIDATION targets, three training runs each, in XFOIL.

Rule, fixed before any result was seen: the recipe with the highest hit rate over ranked and unranked designs together
is the final model. Only that recipe goes to the test targets, once. Writes results/v2/validation_checks.csv and validation.json.
"""
import json
import subprocess
import sys

import numpy as np
import pandas as pd

import xfoil
from config import N_GUIDE, N_RANK, RESULTS
from design import design
from geometry import rms_distance
from models import load_data, load_generator, load_surrogates

NEW = ["--guides", "v2_0", "v2_1"]; X = ["--extra", "generated_labels.npz"]
RECIPES = {                                         # name: options of 03_train_generator.py
    "newguides": NEW,                               # judge networks that have also seen generated shapes
    "relabel": NEW + X,                             # and the generator learns from those shapes too
    "relabel_noadv": NEW + X + ["--adv", "0"],      # same without the GAN part
    "relabel_proj": NEW + X + ["--projection", "--n-critic", "2", "--adv", "0.1"],      # same with the stronger critic
}
SEEDS = (0, 1, 2)
out = RESULTS / "v2"; out.mkdir(exist_ok=True)
if "--check-only" not in sys.argv:
    todo = [[sys.executable, "03_train_generator.py", "--name", n, "--seed", str(k), "--beta", "0.15", "--cons", "1.0", *o] for k in SEEDS for n, o in RECIPES.items()]
    for i in range(0, len(todo), 4):
        if any([j.wait() for j in [subprocess.Popen(q) for q in todo[i:i + 4]]]):
            sys.exit("training failed")
d = load_data(); c = d["row_cond"]
q = np.random.default_rng(1).permutation(np.flatnonzero((d["row_split"] == "val") & (c[:, 2] >= 0) & (c[:, 2] <= 10)))
_, first = np.unique(d["family"][d["row_airfoil"][q]], return_index=True)
T = c[q[np.sort(first)][:60]]                      # the same 60 as in step 2b
old, new = load_surrogates(range(N_GUIDE, N_GUIDE + N_RANK)), load_surrogates([f"v2_{i}" for i in range(N_GUIDE, N_GUIDE + N_RANK)])
runs, meta, shape = [], [], []
for name, net, judges in [("version1", "full", old), ("version1_newjudges", "full", new), *[(n, n, new) for n in RECIPES]]:
    for s in SEEDS:
        g = load_generator(f"{net}_s{s}")
        for t, (cl, cd, al, re) in enumerate(T):
            r = design(g, judges, cl, cd, al, re, top=3, seed=t); V = r["candidates"][r["valid"]]
            shape.append((name, s, r["valid"].mean(), rms_distance(V, V)[np.triu_indices(len(V), 1)].mean()))
            for stage, S, P in (("ranked", r["shapes"], r["pred"]), ("raw", V[:3], [(np.nan, np.nan)] * 3)):
                if stage == "raw" and name == "version1_newjudges":
                    continue                       # same shapes as version1
                for k, (y, p) in enumerate(zip(S, P)):
                    runs.append((y, al, re)); meta.append((name, s, stage, t, k, cl, cd, *p))
print(len(runs), "XFOIL checks", flush=True)
res = []
for i in range(0, len(runs), 400):
    res += xfoil.points(runs[i:i + 400]); print(len(res), flush=True)
x = pd.DataFrame([(*m, *(r or (np.nan, np.nan))) for m, r in zip(meta, res)],
                 columns=["recipe", "seed", "stage", "target", "k", "cl", "cd", "cl_net", "cd_net", "cl_xfoil", "cd_xfoil"])
x["hit"] = ((x.cl_xfoil - x.cl).abs() <= 0.05) & ((x.cd_xfoil / x.cd - 1).abs() <= 0.10)
x.to_csv(out / "validation_checks.csv", index=False)
s = x.pivot_table(index="recipe", columns="stage", values="hit"); s["both"] = s.mean(axis=1)
h = pd.DataFrame(shape, columns=["recipe", "seed", "valid", "diversity"]).groupby("recipe")[["valid", "diversity"]].mean()
s = s.join(h); print(s.round(4).to_string()); print(x[x.stage == "ranked"].pivot_table(index="recipe", columns="seed", values="hit").round(3).to_string())
best = s.loc[list(RECIPES), "both"].idxmax()
(out / "validation.json").write_text(json.dumps(dict(table=s.to_dict("index"), chosen=best), indent=2)); print("chosen:", best)
