"""Step 5. Turn the saved checks into the evaluation tables: results/metrics.json, results/RESULTS.md.

Miss = |Cl - target| and |Cd/target - 1|, both from XFOIL. "Hit" = within 0.05 in Cl AND 10 % in Cd.
A shape XFOIL cannot converge counts as a non-hit. 95 % intervals resample the 60 targets.
"""
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, r2_score

import xfoil
from config import DATA, N_GUIDE, N_RANK, RESULTS, SEED
from design import design
from geometry import S, check, is_valid, rms_distance
from models import load_data, load_generator, load_surrogates, predict

rng = np.random.default_rng(SEED)
x = pd.read_csv(RESULTS / "xfoil_checks.csv")
st = pd.read_csv(RESULTS / "generation_stats.csv")
x["dcl"] = (x.cl_xfoil - x.cl_target).abs()
x["dcd"] = (x.cd_xfoil / x.cd_target - 1).abs()
x["conv"] = x.cl_xfoil.notna()
x["hit"] = x.conv & (x.dcl <= 0.05) & (x.dcd <= 0.10)
n_t = x.target.nunique()
boot = rng.integers(0, n_t, (2000, n_t))


def ci(per_target):
    v = np.asarray(per_target, float)
    return [float(v.mean()), *np.percentile(v[boot].mean(1), [2.5, 97.5]).tolist()]


out = {"n_targets": int(n_t), "xfoil": {}}
hits = {}
for (m, s), g in x.groupby(["method", "stage"]):
    by = g.groupby("target")
    hits[m, s] = by.hit.mean().reindex(range(n_t)).to_numpy()
    ok = g[g.conv]
    e_cl, e_cd = ok.cl_xfoil - ok.cl_target, ok.cd_xfoil - ok.cd_target
    out["xfoil"][f"{m}/{s}"] = dict(
        checked=len(g), converged=float(g.conv.mean()), hit_rate=ci(hits[m, s]),
        any_of_3_hits=ci(by.hit.max().reindex(range(n_t))),
        cl_median=float(ok.dcl.median()), cd_median_pct=float(100 * ok.dcd.median()),
        cl_mae=float(e_cl.abs().mean()), cl_rmse=float((e_cl**2).mean() ** 0.5),
        cd_mae=float(e_cd.abs().mean()), cd_rmse=float((e_cd**2).mean() ** 0.5),
        mlp_cl_mae=float((ok.cl_mlp - ok.cl_target).abs().mean()), mlp_cl_rmse=float(((ok.cl_mlp - ok.cl_target) ** 2).mean() ** 0.5),
        mlp_cd_mae=float((ok.cd_mlp - ok.cd_target).abs().mean()), mlp_cd_rmse=float(((ok.cd_mlp - ok.cd_target) ** 2).mean() ** 0.5))
base = hits["full_s0", "ranked"]
out["hit_rate_difference_vs_full"] = {m: ci(base - h) for (m, s), h in hits.items() if s == "ranked" and m != "full_s0"}
main = np.mean([hits[f"full_s{s}", "ranked"] for s in range(3)], axis=0)
out["hit_rate_difference_three_seeds"] = {m: ci(main - hits[m, "ranked"]) for m in ("noconsist_s0", "noadv_s0", "unguided", "lookup")}
near = np.load(DATA / "dataset.npz")
near = pd.Series(rms_distance(near["Y"], near["Y"][near["split"] == "train"]).min(1), index=near["names"])
far = pd.read_csv(RESULTS / "test_targets.csv").source.astype(str).map(near).to_numpy() >= 0.003
out["targets_far_from_training"] = {"n": int(far.sum()), **{m: float(h[far].mean()) for (m, s), h in hits.items() if s == "ranked"}}
out["generation"] = st.groupby("method").mean(numeric_only=True).drop(columns="target").to_dict("index")

d = load_data()
Y, te, tr = d["Y"], d["split"] == "test", d["split"] == "train"
q = d["row_split"] == "test"
t = d["row_cond"][q]
out["surrogate_test"] = {}
for tag, ids in (("single", [N_GUIDE]), ("ranking_ensemble", range(N_GUIDE, N_GUIDE + N_RANK))):
    p, spread = predict(load_surrogates(ids), Y[d["row_airfoil"][q]], t[:, 2], t[:, 3])
    if tag == "single":                              # the test airfoil with the largest total drag error
        worst_id = int(np.bincount(d["row_airfoil"][q], (p[:, 1] - t[:, 1]) ** 2).argmax())
    rest = d["row_airfoil"][q] != worst_id
    f = lambda k: {n: dict(R2=float(r2_score(t[k, i], p[k, i])), RMSE=float(((t[k, i] - p[k, i]) ** 2).mean() ** 0.5),
                           MAE=float(mean_absolute_error(t[k, i], p[k, i]))) for i, n in enumerate(("Cl", "Cd"))}
    out["surrogate_test"][tag] = {"all": f(np.ones(len(p), bool)), "alpha_0_to_10": f((t[:, 2] >= 0) & (t[:, 2] <= 10)),
                                  "without_worst": f(rest)}
out["worst_airfoil"] = dict(name=str(d["names"][worst_id]), thickness=float((Y[worst_id, :101] - Y[worst_id, 101:]).max()))
out["disagreement_logcd"] = {"worst_median": float(np.median(spread[~rest, 1])), "other_median": float(np.median(spread[rest, 1])),
                             "other_99pct": float(np.percentile(spread[rest, 1], 99))}

ev = np.load(DATA / "eval_shapes.npz")
cov = {}
for name, P in {**{k: ev[k] for k in ("full_s0", "noconsist_s0", "noadv_s0", "unguided")}, "training airfoils": Y[tr]}.items():
    n = min(len(P), 1487)
    near = rms_distance(Y[te], P[rng.choice(len(P), n, replace=False)]).min(1)
    cov[name] = dict(shapes=n, within_0p005=float((near < 0.005).mean()), median_nearest=float(np.median(near)))
out["coverage_of_test_airfoils"] = cov

closest = rms_distance(Y[te], Y[tr]).min(1)
out["test_airfoils_near_training"] = {f"within_{r}": float((closest < r).mean()) for r in (0.002, 0.003)}

rules = lambda A: {**{k: float(v.mean()) for k, v in check(A).items()}, "all": float(is_valid(A).mean())}
out["validity"] = {"real test airfoils (raw)": rules(Y[te]), "real test airfoils (CST form)": rules(d["K"][te] @ S.T)}
torch.set_num_threads(1)
gen, sur = load_generator(), load_surrogates(range(N_GUIDE, N_GUIDE + N_RANK))
s = []
for i in range(6):
    t0 = time.perf_counter(); r = design(gen, sur, 0.8, 0.010, 4, 5e5, seed=i); s.append(time.perf_counter() - t0)
t0 = time.perf_counter(); done = [xfoil.point(y, 4, 5e5) for y in r["shapes"]]; tx = (time.perf_counter() - t0) / len(done)
with torch.no_grad():
    t0 = time.perf_counter(); predict(sur, np.repeat(Y[:1], 200, 0), 4, 5e5); tm = (time.perf_counter() - t0) / 200
out["runtime_1_thread"] = dict(design_200_candidates_s=float(np.median(s)), xfoil_one_shape_s=tx, ranking_mlp_per_shape_ms=1000 * tm,
                               screen_200_with_xfoil_s=200 * tx)
(RESULTS / "metrics.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
