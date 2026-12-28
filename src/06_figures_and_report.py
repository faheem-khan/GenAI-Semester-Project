"""Step 6. Draw figures/*.png and write results/RESULTS.md from the saved results only."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIGURES, N_GUIDE, N_RANK, RESULTS
from design import design
from geometry import outline
from models import load_data, load_generator, load_surrogates

BLUE, ORANGE, AQUA, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#b5b5b5", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#cccccc",
                     "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlelocation": "left", "axes.titlesize": 11})
M = json.loads((RESULTS / "metrics.json").read_text())
G = json.loads((RESULTS / "gap_summary.json").read_text())
_old = RESULTS / "old_filter.json"                # only exists if the optional step 4c was run
OLD = json.loads(_old.read_text()) if _old.exists() else None
X, gen, sg = M["xfoil"], M["generation"], M["surrogate_test"]
FAR, BAD, NEAR = M["targets_far_from_training"], M["worst_airfoil"], M["test_airfoils_near_training"]
SEEDS = ["full_s0", "full_s1", "full_s2"]
mean = lambda key, stage="ranked": float(np.mean([X[f"{s}/{stage}"][key][0] if isinstance(X[f"{s}/{stage}"][key], list)
                                                  else X[f"{s}/{stage}"][key] for s in SEEDS]))

# 1. success rates
fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
full_any = np.mean([X[f"{s}/ranked"]["any_of_3_hits"][0] for s in SEEDS])
panels = [("60 typical targets", [("Library lookup", X["lookup/ranked"]["any_of_3_hits"][0], GREY),
                                  ("Our generator", full_any, BLUE),
                                  ("Unguided sampling", X["unguided/ranked"]["any_of_3_hits"][0], GREY)]),
          (f"{G['n_targets']} targets no library airfoil meets",
           [("Library lookup", 0.0, GREY), ("Our generator", np.mean([G[s]["any_of_3_hits"][0] for s in SEEDS]), BLUE),
            ("Unguided sampling", G["unguided"]["any_of_3_hits"][0], GREY)])]
for ax, (title, bars) in zip(axs, panels):
    for i, (n, v, c) in enumerate(bars[::-1]):
        ax.barh(i, 100 * v, 0.55, color=c); ax.text(100 * v + 1.5, i, f"{100 * v:.0f} %", va="center")
    ax.set_yticks(range(3), [b[0] for b in bars[::-1]]); ax.set_xlim(0, 112); ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_title(title); ax.set_xlabel("targets met by at least one of 3 designs, checked in XFOIL (%)", fontsize=8.5)
    ax.tick_params(length=0)
fig.tight_layout(); fig.savefig(FIGURES / "success_rates.png", dpi=170); plt.close(fig)

# 2. asked versus achieved
x = pd.read_csv(RESULTS / "xfoil_checks.csv")
x = x[(x.method == "full_s0") & (x.stage == "ranked") & x.cl_xfoil.notna()]
fig, axs = plt.subplots(1, 2, figsize=(9, 4.2))
for ax, k, lab in ((axs[0], "cl", "lift coefficient Cl"), (axs[1], "cd", "drag coefficient Cd")):
    lo, hi = x[f"{k}_target"].min() * 0.9, max(x[f"{k}_target"].max(), x[f"{k}_xfoil"].max()) * 1.05
    g = np.linspace(lo, hi, 50)
    band = (g - 0.05, g + 0.05) if k == "cl" else (g * 0.9, g * 1.1)
    ax.fill_between(g, *band, color="#e9e9e9", lw=0, label="within tolerance"); ax.plot(g, g, color=GREY, lw=1)
    ax.scatter(x[f"{k}_target"], x[f"{k}_xfoil"], s=26, color=BLUE, edgecolor="white", lw=0.8, label="generated design")
    ax.set(xlabel=f"asked-for {lab}", ylabel=f"XFOIL {lab}")
axs[0].legend(frameon=False, loc="upper left"); axs[0].set_title("Lift (tolerance 0.05)"); axs[1].set_title("Drag (tolerance 10 %)")
fig.tight_layout(); fig.savefig(FIGURES / "asked_vs_achieved.png", dpi=170); plt.close(fig)

# 3. designs for two operating points, one airfoil per panel
fig, axs = plt.subplots(2, 3, figsize=(10, 2.7), sharex=True, sharey=True)
net, sur = load_generator(), load_surrogates(range(N_GUIDE, N_GUIDE + N_RANK))
for row, (cl, cd, al, re) in zip(axs, ((0.6, 0.009, 4, 5e5), (1.2, 0.012, 6, 5e5))):
    for ax, y, p in zip(row, (r := design(net, sur, cl, cd, al, re, top=3))["shapes"], r["pred"]):
        ax.fill(*outline(y).T, color="#dbe9fb"); ax.plot(*outline(y).T, color=BLUE, lw=1.6); ax.set_aspect("equal")
        ax.set_title(f"asked {cl}, {cd}   MLP {p[0]:.2f}, {p[1]:.4f}", fontsize=8.5); ax.tick_params(length=0)
fig.suptitle("Three designs each for two targets (Cl, Cd)", x=0.01, ha="left", fontsize=11)
fig.tight_layout(); fig.savefig(FIGURES / "example_designs.png", dpi=170); plt.close(fig)

# 4. training curves
h = pd.read_csv(RESULTS / "cvaegan_full_s0_history.csv")
fig, axs = plt.subplots(1, 4, figsize=(11, 2.6))
for ax, (k, t) in zip(axs, (("recon", "Reconstruction"), ("kl", "KL (latent space)"), ("critic", "Critic (WGAN-GP)"), ("consistency", "Target consistency"))):
    ax.plot(h.step, h[k], color=BLUE, lw=1.6); ax.set_title(t); ax.set_xlabel("training step"); ax.set_xticks([0, 4500, 9000])
axs[0].set_yscale("log"); axs[3].set_yscale("log")
fig.tight_layout(); fig.savefig(FIGURES / "training_curves.png", dpi=170); plt.close(fig)

# report
pc = lambda v: f"{100 * v:.0f} %"
ci = lambda v: f"{pc(v[0])} ({100 * v[1]:.0f} to {100 * v[2]:.0f})"
L = ["# Results after round 1 of the training", "", "Written by `src/06_figures_and_report.py` from the files in `results/`. Do not edit by hand. The final model is in `FINAL_RESULTS.md`.", "",
     "A **hit** is a design that XFOIL puts within 0.05 of the asked-for Cl *and* within 10 % of the asked-for Cd.",
     "Every shape is solved from two XFOIL starting angles, with a third to settle disagreements. Shapes without an agreed answer count as misses. Brackets are 95 % intervals over the targets.", "",
     f"## 1. {M['n_targets']} typical held-out targets, judged by XFOIL", "",
     "| Method | Hit rate per design | At least 1 of 3 hits | Median Cl miss | Median Cd miss | Cl MAE / RMSE | Cd MAE / RMSE | XFOIL agreed |",
     "|---|---|---|---|---|---|---|---|"]
names = {"full_s0": "**cVAE-GAN, seed 0 (shipped)**", "full_s1": "cVAE-GAN, seed 1", "full_s2": "cVAE-GAN, seed 2",
         "noconsist_s0": "without target-consistency loss", "noadv_s0": "without adversarial loss",
         "unguided": "unguided sampling, same budget", "lookup": "library lookup (training airfoils)", "own": "the target's own airfoil, solved again (ceiling)"}
def line(m, st, label):
    r = X[f"{m}/{st}"]
    return (f"| {label} | {ci(r['hit_rate'])} | {ci(r['any_of_3_hits'])} | {r['cl_median']:.3f} | {r['cd_median_pct']:.1f} % | "
            f"{r['cl_mae']:.3f} / {r['cl_rmse']:.3f} | {r['cd_mae']:.5f} / {r['cd_rmse']:.5f} | {pc(r['converged'])} |")
L += [line(m, "ranked", n) for m, n in names.items()]
pts = lambda v: f"{round(100 * v):+d}" if round(100 * v) else "0"
L += ["", f"Mean of the three seeds: hit rate {pc(mean('hit_rate'))}, at least one of three {pc(full_any)}. "
      f"With the stored values instead of a new XFOIL run, lookup scores {pc(X['lookup/stored']['hit_rate'][0])}.", "",
      f"On the {FAR['n']} targets whose own airfoil is at least 0.003 of the chord from every training airfoil: generator {pc(np.mean([FAR[s] for s in SEEDS]))}, unguided {pc(FAR['unguided'])}, lookup {pc(FAR['lookup'])}.", "",
      "Difference in hit rate, mean of the three seeds minus the other method, in points (95 % interval over the targets; the other networks were trained once):", "",
      "| Compared with | Difference |", "|---|---|",
      *[f"| {names[k]} | {pts(v[0])} ({pts(v[1])} to {pts(v[2])}) |" for k, v in M["hit_rate_difference_three_seeds"].items()], "",
      "An interval that includes 0 means that the difference is not established.", "",
      f"Of the test airfoils, {pc(NEAR['within_0.002'])} are within 0.002 of the chord of a training airfoil and {pc(NEAR['within_0.003'])} within 0.003.", "",
      "Targets come only from rows where the XFOIL runs agreed, so the operating points that are hardest for XFOIL are not tested.", "",
      "Before ranking (first 3 valid shapes, so the conditioning alone):", "",
      "| Method | Hit rate per design | At least 1 of 3 hits | Median Cl miss | Median Cd miss | Cl MAE / RMSE | Cd MAE / RMSE | XFOIL agreed |",
      "|---|---|---|---|---|---|---|---|"]
L += [line(m, "raw", n) for m, n in names.items() if f"{m}/raw" in X]
L += ["", f"## 2. {G['n_targets']} hard targets that no training airfoil meets", "",
      "| Method | Hit rate per design | At least 1 of 3 hits | Median Cl miss | Median Cd miss |", "|---|---|---|---|---|"]
for m in SEEDS + ["unguided", "lookup"]:
    g = G[m]; L.append(f"| {names[m]} | {pc(g['hit_rate'])} | {ci(g['any_of_3_hits'])} | {g['cl_median']:.3f} | {g['cd_median_pct']:.1f} % |")
L += ["", "Lookup scores zero here by construction: these targets were chosen because the library has no answer. "
      f"Of {G['candidate_rows']} candidate rows, {G['reached_again']} were reached again by their own airfoil. {G['library_airfoils_rechecked']} library airfoils close to those "
      f"were solved again too, which left {G['confirmed_rows']} rows. One is kept per airfoil family.", "",
      "## 3. Target tracking measured by the surrogate, and why XFOIL is also needed", "",
      "The concept note asks for the error between the requested values and the surrogate's prediction. "
      "XFOIL's answer for the same designs is beside it.", "",
      "| Method, best 3 designs | Judge | Cl MAE / RMSE | Cd MAE / RMSE |", "|---|---|---|---|"]
for m in ("full_s0", "noconsist_s0", "noadv_s0", "unguided"):
    r = X[f"{m}/ranked"]
    L += [f"| {names[m]} | surrogate | {r['mlp_cl_mae']:.4f} / {r['mlp_cl_rmse']:.4f} | {r['mlp_cd_mae']:.5f} / {r['mlp_cd_rmse']:.5f} |",
          f"| | XFOIL | {r['cl_mae']:.4f} / {r['cl_rmse']:.4f} | {r['cd_mae']:.5f} / {r['cd_rmse']:.5f} |"]
L += ["", "| Method, all valid shapes before ranking | Surrogate Cl MAE / RMSE | Surrogate Cd MAE / RMSE | Yield: valid and on target, per 200 drawn |", "|---|---|---|---|"]
L += [f"| {names[m]} | {gen[m]['mlp_cl_mae']:.3f} / {gen[m]['mlp_cl_mse'] ** 0.5:.3f} | {gen[m]['mlp_cd_mae']:.5f} / {gen[m]['mlp_cd_mse'] ** 0.5:.5f} | {200 * gen[m]['target_yield']:.0f} |"
      for m in ("full_s0", "noconsist_s0", "noadv_s0", "unguided")]
L += ["", "Scoring the shipped model's best designs with the surrogate alone would make them look about "
      f"{X['full_s0/ranked']['cl_mae'] / X['full_s0/ranked']['mlp_cl_mae']:.1f} (Cl) and {X['full_s0/ranked']['cd_mae'] / X['full_s0/ranked']['mlp_cd_mae']:.1f} (Cd) times better than they are.", "",
      "## 4. Geometric validity", "", "| Shapes | Pass all rules | Self-intersection | Thickness 6 to 30 % | Closed ends | Smooth | Panel angle |", "|---|---|---|---|---|---|---|"]
R = ["no_self_intersection", "thickness_6_to_30pct", "closed_nose_and_tail", "smooth", "panel_angle"]
g = gen["full_s0"]
L.append(f"| Generated, before filtering | {100 * g['valid']:.1f} % | " + " | ".join(f"{100 * g['rule_' + r]:.1f} %" for r in R) + " |")
L.append("| Generated, after filtering | 100 % | " + " | ".join(["100 %"] * 5) + " |")
for n, v in M["validity"].items():
    L.append(f"| {n[0].upper() + n[1:]} | {100 * v['all']:.1f} % | " + " | ".join(f"{100 * v[r]:.1f} %" for r in R) + " |")
if OLD:
    L += ["", f"Under the earlier project's own filter, {pc(OLD['new_model'])} of 3,000 new shapes pass against {pc(OLD['earlier_vaegan'])} for the earlier VAE-GAN. "
          "The main change behind this is that the new decoder outputs CST coefficients instead of free points (not isolated by an ablation)."]
L += ["", "## 5. Diversity, novelty, coverage", "", "Distances are RMS height differences in fractions of the chord.", "",
      "| Method | Spread among designs for one target | Median distance to nearest training airfoil | Near-copies (< 0.0015) | Test airfoils with a generated shape within 0.005 |", "|---|---|---|---|---|"]
C = M["coverage_of_test_airfoils"]
for m in ("full_s0", "noconsist_s0", "noadv_s0", "unguided"):
    L.append(f"| {names[m]} | {gen[m]['diversity']:.4f} | {gen[m]['novelty']:.4f} | {pc(gen[m]['copies'])} | {pc(C[m]['within_0p005'])} |")
L += [f"| the training airfoils themselves | | | | {pc(C['training airfoils']['within_0p005'])} |", "",
      "## 6. Surrogate accuracy on unseen test airfoils", "", "| Model | Rows | Cl R² | Cl RMSE | Cd R² | Cd RMSE |", "|---|---|---|---|---|---|"]
for t, n in (("single", "One MLP"), ("ranking_ensemble", "Three-MLP ranking ensemble")):
    for k, r in (("all", "all angles"), ("without_worst", f"all angles, without {BAD['name']}"), ("alpha_0_to_10", "0 to 10 degrees")):
        s = sg[t][k]; L.append(f"| {n} | {r} | {s['Cl']['R2']:.3f} | {s['Cl']['RMSE']:.3f} | {s['Cd']['R2']:.3f} | {s['Cd']['RMSE']:.4f} |")
D, T = M["disagreement_logcd"], M["runtime_1_thread"]
L += ["", f"The three MLPs disagree about the worst test airfoil, {BAD['name']} ({100 * BAD['thickness']:.0f} % thick), {D['worst_median'] / D['other_median']:.0f} times as much as about a typical airfoil. "
      "The ranking subtracts points for such disagreement.", "",
      "## 7. Speed (one CPU thread)", "", f"* Generate, filter and rank 200 candidates: {1000 * T['design_200_candidates_s']:.0f} ms.",
      f"* One XFOIL check (two or three runs, see `src/xfoil.py`): {T['xfoil_one_shape_s']:.2f} s, so checking all 200 would take about {T['screen_200_with_xfoil_s']:.0f} s "
      f"({T['screen_200_with_xfoil_s'] / T['design_200_candidates_s']:,.0f} times longer).",
      "", "Figures: `figures/success_rates.png`, `asked_vs_achieved.png`, `example_designs.png`, `training_curves.png`.", ""]
_b = RESULTS / "before_correction"
if _b.exists():
    P, PG = json.loads((_b / "metrics.json").read_text()), json.loads((_b / "gap_summary.json").read_text())
    three = lambda q, k: pc(np.mean([(q[f"{s}/ranked"] if f"{s}/ranked" in q else q[s])[k][0] for s in SEEDS]))
    one = lambda q, k: pc(q["xfoil"][k]["hit_rate"][0])
    L += ["## 8. Before and after the drag correction", "",
          "The first version of this project used labels from one sweep that started at -5 degrees and sometimes held far too little drag. "
          "Both columns below are judged with the labels and sweep of their own version, and the targets differ, so small changes mean nothing.", "",
          "| | First version | Corrected |", "|---|---|---|",
          f"| Generator hit rate, ordinary targets | {three(P['xfoil'], 'hit_rate')} | {three(X, 'hit_rate')} |",
          f"| Generator, at least 1 of 3, ordinary | {three(P['xfoil'], 'any_of_3_hits')} | {three(X, 'any_of_3_hits')} |",
          f"| Unguided hit rate, ordinary | {one(P, 'unguided/ranked')} | {one(M, 'unguided/ranked')} |",
          f"| Library lookup hit rate, ordinary, stored values | {one(P, 'lookup/ranked')} | {one(M, 'lookup/stored')} |",
          f"| Hard targets | {PG['n_targets']}, of which 11 were real | {G['n_targets']}, all confirmed |",
          f"| Generator, at least 1 of 3, hard | {three(PG, 'any_of_3_hits')} | {three(G, 'any_of_3_hits')} |",
          f"| Surrogate Cd R², 0 to 10 degrees | {P['surrogate_test']['ranking_ensemble']['alpha_0_to_10']['Cd']['R2']:.3f} | {sg['ranking_ensemble']['alpha_0_to_10']['Cd']['R2']:.3f} |", "",
          "The full first version of the results is in `results/before_correction/`.", ""]
(RESULTS / "RESULTS.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
