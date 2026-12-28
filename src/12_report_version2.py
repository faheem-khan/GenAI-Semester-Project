"""Step 12. Turn the saved checks of steps 9 to 11 into results/FINAL_RESULTS.md. No XFOIL needed."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from config import DATA, RESULTS, SEED, ROUNDS
from models import load_data, load_surrogates, predict

V2 = RESULTS / "v2"
x = pd.read_csv(V2 / "test_checks.csv"); val = json.loads((V2 / "validation.json").read_text())["table"]
shapes = json.loads((V2 / "test.json").read_text())["shapes"]
rng = np.random.default_rng(SEED)
NAMES = {"version1": "After round 1", "version1_newjudges": "Round 1 generator, final ranking networks", "version2": "**Final model**",
         "version2_noadv": "Final model without the adversarial (GAN) loss", "version2_unguided": "Unguided sampling",
         "noconsist": "Round 1 without the target-consistency loss", "noadv": "Round 1 without the adversarial (GAN) loss"}
RECIPES = {"version1": "After round 1", "version1_newjudges": "Round 1 generator, final ranking networks", "newguides": "Generator trained with the retrained networks",
           "relabel": "**+ learns from the labelled generated shapes (final model)**", "relabel_noadv": "the same without the GAN loss",
           "relabel_proj": "the same with a stronger, projection critic"}
pc = lambda v: "" if pd.isna(v) else f"{100 * v:.0f} %"


def per_target(kind, stage, col="hit"):
    q = x[(x.kind == kind) & (x.stage == stage)]
    n = q.target.max() + 1
    if col == "any":
        h = q.groupby(["method", "seed", "target"]).hit.max().groupby(["method", "target"]).mean()
    else:
        h = q.groupby(["method", "target"]).hit.mean()
    return h.unstack(0).reindex(range(n), fill_value=0.0)


def points(diff):
    diff = np.asarray(diff, float); m = diff[rng.integers(0, len(diff), (4000, len(diff)))].mean(1)
    s = lambda v: f"{round(100 * v) + 0:+d}".replace("+0", "0")
    return f"{s(diff.mean())} ({s(np.percentile(m, 2.5))} to {s(np.percentile(m, 97.5))})"


out = ["# Results of the final model", "",
       "Written by `src/12_report_version2.py`. Every number is the mean of three training runs. Hit = XFOIL within 0.05 Cl and 10 % Cd.", "",
       "**How it was trained.** Round 1: all networks learn from real airfoils. Round 2: XFOIL solved about 9,700 shapes drawn by the model for *training* targets",
       "(`09`), and the judge networks were trained again with them (`02 --extra`), and so was the generator (`03 --guides --extra`).", "",
       "## 1. Choice on 60 validation targets", "", "| Recipe | Best 3 designs | Before ranking | Valid | Spread |", "|---|---|---|---|---|"]
for k, n in RECIPES.items():
    r = val[k]; out.append(f"| {n} | {pc(r['ranked'])} | {pc(r['raw'])} | {pc(r['valid'])} | {r['diversity']:.4f} |")
out += ["", "The rule set beforehand (highest mean of the two hit rates) picks the recipe without the GAN loss. This project is about a VAE-GAN, and",
        "the designs of that recipe differ less from each other, so the recipe *with* the GAN loss became the final model. This was decided before the test targets were used.", "",
        "## 2. The 60 test targets, used once", "",
        "| Method | Best 3 designs | At least 1 of 3 | Before ranking | Best 3, minus round 1, in points (95 % interval) |", "|---|---|---|---|---|"]
H, A, R = per_target("typical", "ranked"), per_target("typical", "ranked", "any"), per_target("typical", "raw")
old = pd.read_csv(RESULTS / "xfoil_checks.csv"); old = old[(old.method == "lookup") & (old.stage == "ranked")]
hit = ((old.cl_xfoil - old.cl_target).abs() <= 0.05) & ((old.cd_xfoil / old.cd_target - 1).abs() <= 0.10)
look = hit.groupby(old.target).mean().to_numpy(); look1 = hit.groupby(old.target).max().to_numpy(float)
for k, n in NAMES.items():
    out.append(f"| {n} | {pc(H[k].mean())} | {pc(A[k].mean())} | {pc(R[k].mean()) if k in R else ''} | {'' if k == 'version1' else points(H[k] - H['version1'])} |")
out.append(f"| Library lookup | {pc(look.mean())} | {pc(look1.mean())} | | {points(look - H['version1'])} |")
out += ["", "| Final model compared with | Best 3 designs, in points (95 % interval) |", "|---|---|",
        *[f"| {n} | {points(H['version2'] - v)} |" for n, v in (("its own unguided sampling", H["version2_unguided"]), ("itself without the GAN loss", H["version2_noadv"]), ("the round 1 generator with the final ranking networks", H["version1_newjudges"]), ("library lookup", look))],
        "", "| Model after round 1 (three runs each) compared with | Best 3 designs | Before ranking |", "|---|---|---|",
        *[f"| {n} | {points(H['version1'] - H[k])} | {points(R['version1'] - R[k])} |" for n, k in (("without the target-consistency loss", "noconsist"), ("without the GAN loss", "noadv"))],
        "", "An interval that touches 0 means that the difference is not established. The intervals cover the choice of targets, not the luck of training.", "",
        "| Runs | " + " | ".join(f"Run {i}" for i in (1, 2, 3)) + " |", "|---|---|---|---|"]
s = x[(x.kind == "typical") & (x.stage == "ranked")].pivot_table(index="method", columns="seed", values="hit")
out += [f"| {n} | " + " | ".join(pc(v) for v in s.loc[k]) + " |" for k, n in NAMES.items()]
HH, HA = per_target("hard", "ranked"), per_target("hard", "ranked", "any")
out += ["", f"## 3. The {len(HH)} hard targets that no training airfoil meets", "", "| Method | Best 3 designs | At least 1 of 3 |", "|---|---|---|",
        *[f"| {n} | {pc(HH[k].mean())} | {pc(HA[k].mean())} |" for k, n in NAMES.items()],
        "", f"Final model minus the model after round 1, at least 1 of 3: {points(HA['version2'] - HA['version1'])} points; minus its unguided sampling: {points(HA['version2'] - HA['version2_unguided'])}.", "",
        "## 4. Shapes for the 60 test targets", "", "| Method | Valid before filter | Spread between designs | Median distance to nearest training airfoil |", "|---|---|---|---|",
        *[f"| {NAMES[k]} | {100 * shapes[k]['valid']:.1f} % | {shapes[k]['diversity']:.4f} | {shapes[k]['novelty']:.4f} |" for k in NAMES if k in shapes and k != "version1_newjudges"]]
d = load_data(); q = (d["row_split"] == "test") & (d["row_cond"][:, 2] >= 0) & (d["row_cond"][:, 2] <= 10)
z = np.load(DATA / "generated_labels.npz"); m = z["group"] % 10 == 0
out += ["", "## 5. The three ranking networks", "", "| Networks | Real test airfoils, 0 to 10 degrees: Cl R², Cd R² | Generated shapes kept out of training: Cl RMSE, typical Cd error | Cd within 10 % |", "|---|---|---|---|"]
for v in (1, 2):
    net = load_surrogates(ROUNDS[v][1]); t = d["row_cond"][q]
    p, _ = predict(net, d["Y"][d["row_airfoil"][q]], t[:, 2], t[:, 3]); g, _ = predict(net, z["Y"][m], z["cond"][m, 2], z["cond"][m, 3]); c = z["cond"][m]
    e = np.abs(g[:, 1] / c[:, 1] - 1)
    out.append(f"| After round {v} | {r2_score(t[:, 0], p[:, 0]):.3f}, {r2_score(t[:, 1], p[:, 1]):.3f} | {((g[:, 0] - c[:, 0])**2).mean()**.5:.3f}, {100 * np.median(e):.1f} % | {pc((e <= 0.1).mean())} |")
r = x[(x.kind == "typical") & (x.stage == "ranked") & x.cl_xfoil.notna()]
out += ["", "## 6. Tracking error of the best 3 designs", "", "| Method | Judge | Cl MAE / RMSE | Cd MAE / RMSE |", "|---|---|---|---|"]
for k in ("version1", "version2"):
    for who in ("net", "xfoil"):
        a = r[r.method == k]; e1, e2 = a[f"cl_{who}"] - a.cl, a[f"cd_{who}"] - a.cd
        out.append(f"| {NAMES[k]} | {'networks' if who == 'net' else 'XFOIL'} | {e1.abs().mean():.4f} / {(e1**2).mean()**.5:.4f} | {e2.abs().mean():.5f} / {(e2**2).mean()**.5:.5f} |")
(RESULTS / "FINAL_RESULTS.md").write_text("\n".join(out) + "\n", encoding="utf-8"); print("\n".join(out))
