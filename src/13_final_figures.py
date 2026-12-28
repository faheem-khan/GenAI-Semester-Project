"""Step 13. Draw the report figures of the final model: figures/final_*.png. Needs XFOIL for the five designs of the first figure."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import xfoil
from config import FIGURES, NEAR_DUPLICATE_RMS, RESULTS, ROUNDS
from design import design
from geometry import outline, rms_distance
from models import load_data, load_generator, load_surrogates

BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#b5b5b5", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#cccccc",
                     "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlelocation": "left", "axes.titlesize": 11, "legend.frameon": False, "savefig.dpi": 160})
net, judges = load_generator(ROUNDS[2][0]), load_surrogates(ROUNDS[2][1])
d = load_data()
x = pd.read_csv(RESULTS / "v2/test_checks.csv")
x = x[(x.method == "version2") & (x.stage == "ranked")]


def save(fig, name):
    fig.tight_layout(); fig.savefig(FIGURES / name); plt.close(fig); print("figures/" + name)


def foil(ax, y, **k):
    ax.plot(*outline(y).T, **k); ax.set_aspect("equal")


# 1. one request from start to finish
cl, cd, alpha, re = 1.2, 0.012, 6, 5e5
r = design(net, judges, cl, cd, alpha, re, top=200)
best, solved = r["shapes"][:5], np.array(xfoil.points([(y, alpha, re) for y in r["shapes"][:5]]))
fig = plt.figure(figsize=(12, 4.4)); gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1])
ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[:, 1]), fig.add_subplot(gs[1, 0])]
for y in r["shapes"][::3]: foil(ax[0], y, color=GREY, lw=0.6, alpha=0.6)
ax[0].set_title(f"1. Draw 200: {r['n_valid']} pass the geometry rules (every third shown)", fontsize=10)
ax[1].add_patch(plt.Rectangle((cl - 0.05, cd * 0.9), 0.1, cd * 0.2, color="#e9e9e9", zorder=0))
ax[1].scatter(*r["pred"].T, s=10, color=GREY, label="valid shapes (networks)")
ax[1].scatter(*r["pred"][:5].T, s=34, color=BLUE, label="best five (networks)")
ax[1].scatter(*solved.T, s=40, marker="x", color=INK, label="same five (XFOIL)")
ax[1].legend(fontsize=8, loc="upper left"); ax[1].set(xlabel="Cl", ylabel="Cd", xlim=(1.13, 1.27), ylim=(0.0104, 0.0146)); ax[1].set_title("2. Predict and rank (box = tolerance)", fontsize=10)
for y in best: foil(ax[2], y, color=BLUE, lw=1.3, alpha=0.8)
ax[2].set_title("3. The best five", fontsize=10)
save(fig, "final_one_request.png")

# 2. distance to known airfoils, and the hard requests of training run 1
targets = pd.read_csv(RESULTS / "test_targets.csv")
shapes = [design(net, judges, t.cl, t.cd, t.alpha, t.re, top=1, seed=i) for i, t in targets.iterrows()]
shapes = np.concatenate([s["candidates"][s["valid"]][:50] for s in shapes])
train = d["Y"][d["split"] == "train"]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8)); bins = np.linspace(0, 0.012, 49)
for q, color, name in ((shapes, BLUE, "generated shapes"), (d["Y"][d["split"] == "test"], ORANGE, "real test airfoils")):
    dist = rms_distance(q, train).min(1)
    ax[0].hist(dist, bins, weights=np.full(len(dist), 100 / len(dist)), histtype="step", lw=2, color=color, label=name)
ax[0].axvline(NEAR_DUPLICATE_RMS, color=INK, lw=1, ls="--")
ax[0].text(NEAR_DUPLICATE_RMS + 1e-4, 15.6, "near-copy limit", fontsize=8.5, color=INK2, va="top"); ax[0].set_ylim(0, 16)
ax[0].legend(); ax[0].set(title="How far from the closest training airfoil", xlabel="RMS distance (chords)", ylabel="% of shapes")
h = x[(x.kind == "hard") & (x.seed == 0)].groupby("target").agg(cl=("cl", "first"), cd=("cd", "first"), hit=("hit", "max"))
met = h.hit.astype(bool)
c = d["row_cond"]; q = c[(d["row_split"] == "train") & (c[:, 2] >= 0) & (c[:, 2] <= 10)]
q = q[np.random.default_rng(0).choice(len(q), 6000, replace=False)]
ax[1].scatter(q[:, 0], q[:, 1], s=3, color="#dddddd", lw=0, label="training results, 0 to 10 degrees")
ax[1].scatter(h.cl[~met], h.cd[~met], s=34, marker="x", color=ORANGE, label=f"hard request missed ({(~met).sum()})")
ax[1].scatter(h.cl[met], h.cd[met], s=34, color=BLUE, label=f"hard request met ({met.sum()})")
ax[1].set_yscale("log"); ax[1].set_yticks([0.005, 0.01, 0.02, 0.05, 0.1], ["0.005", "0.01", "0.02", "0.05", "0.1"]); ax[1].minorticks_off()
ax[1].set_ylim(0.0025, 0.6); ax[1].legend(fontsize=8.5, loc="upper left"); ax[1].set(title="Where the hard requests sit", xlabel="Cl", ylabel="Cd")
save(fig, "final_novelty_and_hard.png")

# 3. the same designs judged by the networks and by XFOIL
t = x[(x.kind == "typical") & x.cl_xfoil.notna()]
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8), sharex=True, sharey=True)
for a, w, name in zip(ax, ("net", "xfoil"), ("Judged by the ranking networks", "Judged by XFOIL")):
    a.add_patch(plt.Rectangle((-0.05, -10), 0.1, 20, color="#e9e9e9", zorder=0))
    a.scatter(t[f"cl_{w}"] - t.cl, 100 * (t[f"cd_{w}"] / t.cd - 1), s=12, color=BLUE, alpha=0.5, lw=0); a.set(title=name, xlabel="miss in Cl")
ax[0].set_ylabel("miss in Cd (%)"); save(fig, "final_two_judges.png")
