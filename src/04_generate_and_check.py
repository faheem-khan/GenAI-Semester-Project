"""Step 4. Ask every method for the same 60 held-out targets and let XFOIL judge the answers.

A target is the (Cl, Cd) that a real test airfoil reaches at some alpha (0..10) and Re.
No test airfoil, nor any near-copy of one, was used in training.

  full        conditional VAE-GAN, 200 candidates, geometry filter, ranked, best 3
  noconsist   same without the target-consistency loss
  noadv       same without the adversarial loss
  unguided    same generator but fed random training conditions; same filter, ranking and budget
  lookup      the 3 training airfoils whose stored XFOIL values are closest (no generation)
  own         the target's own airfoil, solved again. It shows how repeatable XFOIL and our shape format are:
              no method can be expected to do better than this.
Every shape goes through the same XFOIL check. "stored" rows hold the lookup airfoils' stored values instead.
"raw" rows are the first 3 valid shapes before ranking, i.e. what conditioning alone achieves.

Writes results/xfoil_checks.csv (one row per checked shape), results/generation_stats.csv,
data/eval_shapes.npz.
"""
import time

import numpy as np
import pandas as pd
import torch

import xfoil
from config import DATA, LATENT, N_GUIDE, N_RANK, RESULTS, SEED
from design import rank, target_miss
from geometry import check, is_valid, rms_distance
from models import condition, generate, load_data, load_generator, load_surrogates

N_TARGETS, N_CAND, TOP = 60, 200, 3
torch.set_num_threads(4)
d = load_data()
cond, row_air, Y = d["row_cond"], d["row_airfoil"], d["Y"]
rng = np.random.default_rng(SEED)

usable = (d["row_split"] == "test") & (cond[:, 2] >= 0) & (cond[:, 2] <= 10)
q = rng.permutation(np.flatnonzero(usable))
_, first = np.unique(d["family"][row_air[q]], return_index=True)      # at most one target per family
q = q[np.sort(first)][:N_TARGETS]
targets = pd.DataFrame(cond[q], columns=["cl", "cd", "alpha", "re"]).assign(source=d["names"][row_air[q]])
targets.to_csv(RESULTS / "test_targets.csv", index_label="target")
print(len(targets), "targets")

rankers = load_surrogates(range(N_GUIDE, N_GUIDE + N_RANK))
train_rows = np.flatnonzero(d["row_split"] == "train")
Ytr = Y[d["split"] == "train"]
jobs, meta, stats, kept = [], [], [], {}


def add(method, stage, t, shapes, pred):
    tg = targets.iloc[t]
    for k, (y, p) in enumerate(zip(shapes, pred)):
        jobs.append((y, tg.alpha, tg.re))
        meta.append((method, stage, t, k, tg.cl, tg.cd, p[0], p[1]))


for method in ["full_s0", "full_s1", "full_s2", "noconsist_s0", "noadv_s0", "unguided"]:
    gen = load_generator("full_s0" if method == "unguided" else method)
    for t, tg in targets.iterrows():
        t0 = time.perf_counter()
        if method == "unguided":
            c = torch.tensor(condition(*cond[rng.choice(train_rows, N_CAND)].T))
            with torch.no_grad():
                cand = gen.decode(torch.randn(N_CAND, LATENT, generator=torch.Generator().manual_seed(t)), c).numpy()
        else:
            cand = generate(gen, tg.cl, tg.cd, tg.alpha, tg.re, N_CAND, seed=t)
        rules = check(cand)
        ok = np.logical_and.reduce(list(rules.values()))
        V = cand[ok]
        order, pred, _ = rank(V, tg.cl, tg.cd, tg.alpha, tg.re, rankers)
        sec = time.perf_counter() - t0
        add(method, "ranked", t, V[order[:TOP]], pred[order[:TOP]])
        if method != "unguided":
            add(method, "raw", t, V[:TOP], pred[:TOP])
        D = rms_distance(V, V)
        near = rms_distance(V, Ytr).min(1)
        stats.append(dict(method=method, target=t, valid=ok.mean(), seconds=sec,
                          diversity=D[np.triu_indices(len(V), 1)].mean(),
                          novelty=np.median(near), copies=(near < 0.0015).mean(),
                          novelty_top=np.median(near[order[:TOP]]), mlp_cl_mae=np.abs(pred[:, 0] - tg.cl).mean(),
                          mlp_cl_mse=((pred[:, 0] - tg.cl) ** 2).mean(), mlp_cd_mae=np.abs(pred[:, 1] - tg.cd).mean(),
                          mlp_cd_mse=((pred[:, 1] - tg.cd) ** 2).mean(), mlp_cd_mape=np.abs(pred[:, 1] / tg.cd - 1).mean(),
                          target_yield=((np.abs(pred[:, 0] - tg.cl) <= 0.05) & (np.abs(pred[:, 1] / tg.cd - 1) <= 0.10)).sum() / N_CAND,
                          **{f"rule_{k}": v.mean() for k, v in rules.items()}))
        kept.setdefault(method, []).append(V[:50])
pd.DataFrame(stats).to_csv(RESULTS / "generation_stats.csv", index=False)
np.savez_compressed(DATA / "eval_shapes.npz", **{m: np.concatenate(v) for m, v in kept.items()})

stored = []
for t, tg in targets.iterrows():
    c = cond[train_rows]
    same = np.flatnonzero((c[:, 2] == np.float32(tg.alpha)) & (c[:, 3] == np.float32(tg.re)))
    o = same[np.argsort(target_miss(c[same, :2], tg.cl, tg.cd))[:TOP]]
    add("lookup", "ranked", t, Y[row_air[train_rows[o]]], np.full((TOP, 2), np.nan))
    stored += [("lookup", "stored", t, k, tg.cl, tg.cd, np.nan, np.nan, *c[i, :2]) for k, i in enumerate(o)]
    add("own", "ranked", t, Y[d["names"] == tg.source], np.full((1, 2), np.nan))

print(len(jobs), "XFOIL checks"); t0 = time.time()
res = xfoil.points(jobs)
print(f"{time.time() - t0:.0f} s")
rows = [(*m, *(r or (np.nan, np.nan))) for m, r in zip(meta, res)]
rows += stored
pd.DataFrame(rows, columns=["method", "stage", "target", "k", "cl_target", "cd_target", "cl_mlp", "cd_mlp",
                            "cl_xfoil", "cd_xfoil"]).to_csv(RESULTS / "xfoil_checks.csv", index=False)
