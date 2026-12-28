"""Step 2b. Choose the generator's two loss weights on validation targets (never the test set).

Trains four settings with two seeds each, asks every one for the same 60 validation targets, and checks
the first 2 valid shapes and the best 2 ranked shapes in XFOIL.
Rule, fixed in advance: the setting with the highest hit rate over all these designs is used in step 3.
Writes results/tuning/summary.csv, results/tuning/README.md and results/tuning/choice.json.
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

SETTINGS = {"tune_a": (0.02, 0.3), "tune_b": (0.05, 0.3), "tune_c": (0.05, 1.0), "tune_d": (0.15, 1.0)}    # beta, consistency weight
SEEDS = (10, 11)                                       # not used by the final networks
out = RESULTS / "tuning"; out.mkdir(exist_ok=True)
commands = [[sys.executable, "03_train_generator.py", "--name", n, "--seed", str(k), "--beta", str(b), "--cons", str(w)]
            for k in SEEDS for n, (b, w) in SETTINGS.items()]
for i in range(0, len(commands), 4):
    if any([j.wait() for j in [subprocess.Popen(q) for q in commands[i:i + 4]]]):
        sys.exit("training failed")

d = load_data(); c = d["row_cond"]
q = np.random.default_rng(1).permutation(np.flatnonzero((d["row_split"] == "val") & (c[:, 2] >= 0) & (c[:, 2] <= 10)))
_, first = np.unique(d["family"][d["row_airfoil"][q]], return_index=True)      # one target per family
T = c[q[np.sort(first)][:60]]
rankers, runs, meta, shape = load_surrogates(range(N_GUIDE, N_GUIDE + N_RANK)), [], [], {}
nets = {(n, k): load_generator(f"{n}_s{k}") for n in SETTINGS for k in SEEDS}
for name in SETTINGS:
    valid, spread = [], []
    for seed, t in ((k, t) for k in SEEDS for t in range(len(T))):
        g, (cl, cd, al, re) = nets[name, seed], T[t]
        r = design(g, rankers, cl, cd, al, re, top=2, seed=t); V = r["candidates"][r["valid"]]
        valid.append(r["valid"].mean()); spread.append(rms_distance(V, V)[np.triu_indices(len(V), 1)].mean())
        for stage, shapes in (("unranked", V[:2]), ("ranked", r["shapes"])):
            for y in shapes:
                runs.append((y, al, re)); meta.append((name, stage, cl, cd))
    shape[name] = (np.mean(valid), np.mean(spread))
x = pd.DataFrame(meta, columns=["name", "stage", "cl", "cd"])
x["cl_x"], x["cd_x"] = zip(*[r or (np.nan, np.nan) for r in xfoil.points(runs)])
x["dcl"], x["dcd"] = (x.cl_x - x.cl).abs(), 100 * (x.cd_x / x.cd - 1).abs()
x["hit"] = (x.dcl <= 0.05) & (x.dcd <= 10)
rows = []
for name, (b, w) in SETTINGS.items():
    r = dict(beta=b, consistency=w, valid=shape[name][0], diversity=shape[name][1], hit_all=x[x["name"] == name].hit.mean())
    for stage in ("unranked", "ranked"):
        g = x[(x["name"] == name) & (x["stage"] == stage)]
        r |= {f"{stage}_hit": g.hit.mean(), f"{stage}_cl_miss": g.dcl.median(), f"{stage}_cd_miss_pct": g.dcd.median()}
    rows.append(r)
s = pd.DataFrame(rows, index=list(SETTINGS)); s.to_csv(out / "summary.csv", index_label="name")
best = s.hit_all.idxmax()
(out / "choice.json").write_text(json.dumps(dict(beta=SETTINGS[best][0], cons=SETTINGS[best][1])))
L = [f"Four settings compared on {len(T)} validation targets (never the test set), two training runs each, checked in XFOIL. Written by `src/02b_tune.py`.",
     "A miss is the median distance from the target. The bold row has the highest hit rate over all designs and is the one used.", "",
     "| beta | consistency weight | valid | diversity (RMS, chords) | unranked: hit rate, Cl miss, Cd miss | ranked: hit rate, Cl miss, Cd miss | all designs: hit rate |", "|---|---|---|---|---|---|---|"]
for n, r in s.iterrows():
    f = "**" if n == best else ""
    L.append(f"| {f}{r.beta:g}{f} | {f}{r.consistency:g}{f} | {100 * r.valid:.0f} % | {r.diversity:.4f} | {100 * r.unranked_hit:.0f} %, {r.unranked_cl_miss:.3f}, {r.unranked_cd_miss_pct:.1f} % "
             f"| {100 * r.ranked_hit:.0f} %, {r.ranked_cl_miss:.3f}, {r.ranked_cd_miss_pct:.1f} % | {100 * r.hit_all:.0f} % |")
(out / "README.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
