"""Step 8 (optional). Draw the teaching figures in figures/guide/ from the saved data and models."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA

from config import DATA, BENCHMARK_DIR, FIGURES, LATENT, N_GUIDE, N_RANK, NEAR_DUPLICATE_RMS, NS, RESULTS, laminar_plate_cd
from design import rank
from geometry import S, TE_L, TE_U, X, check, fit_cst, outline, read_dat, rms_distance, split_surfaces
from models import condition, generate, load_data, load_generator, load_surrogates, predict

BLUE, ORANGE, AQUA, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#b5b5b5", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#cccccc",
                     "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlelocation": "left", "axes.titlesize": 11, "legend.frameon": False, "savefig.dpi": 160})
OUT = FIGURES / "guide"; OUT.mkdir(exist_ok=True)
d = load_data(); Y, K, names, split = d["Y"], d["K"], list(d["names"]), d["split"]
c, air = d["row_cond"], d["row_airfoil"]
gen = load_generator(); rankers = load_surrogates(range(N_GUIDE, N_GUIDE + N_RANK))


def save(fig, name):
    fig.tight_layout(); fig.savefig(OUT / name); plt.close(fig); print(name)


def foil(ax, y, **k):
    ax.plot(*outline(y).T, **k); ax.set_aspect("equal")


# 1. from a .dat file to 202 numbers
if BENCHMARK_DIR.exists():
    raw = read_dat(BENCHMARK_DIR / "data/repaneled/ag04.dat")
    y = split_surfaces(raw)
    fig, ax = plt.subplots(2, 1, figsize=(9, 5))
    s = ax[0].scatter(*raw.T, c=np.arange(201), cmap="Blues", vmin=-60, s=14); ax[0].set_aspect("equal")
    ax[0].annotate("line 1: start at the tail", raw[0], (0.86, 0.075), color=INK2, arrowprops=dict(arrowstyle="-", color=GREY))
    ax[0].annotate("line 101: the nose", raw[100], (0.02, 0.09), color=INK2, arrowprops=dict(arrowstyle="-", color=GREY))
    ax[0].annotate("line 201: back at the tail", raw[200], (0.80, -0.055), color=INK2, arrowprops=dict(arrowstyle="-", color=GREY))
    ax[0].set(title="ag04.dat: 201 (x, y) points going once around the airfoil", ylim=(-0.07, 0.11), ylabel="y")
    ax[1].plot(np.arange(101), y[:NS], ".", color=BLUE, ms=5, label="numbers 0 to 100: upper surface")
    ax[1].plot(np.arange(101, 202), y[NS:], ".", color=ORANGE, ms=5, label="numbers 101 to 201: lower surface")
    ax[1].legend(); ax[1].set(title="The same airfoil as one row of Y: 202 heights, nose to tail twice", xlabel="position in the row", ylabel="height y")
    save(fig, "01_dat_to_row.png")

# 2. the first labels against the corrected ones
new = pd.read_csv(DATA / "xfoil_labels.csv", dtype={"name": str}).rename(columns={"name": "airfoil", "Cl": "cl", "Cd": "cd", "Re": "re"})
first = pd.read_csv(RESULTS / "before_correction/xfoil_labels_from_minus5.csv", dtype={"airfoil": str})
fig, ax = plt.subplots(2, 1, figsize=(9, 4.8), sharex=True, sharey=True); b = np.geomspace(0.2, 40, 90)
for a, q, n in zip(ax, (first, new), ("First labels: XFOIL started at -5 degrees", "Corrected labels: at least two XFOIL runs agree")):
    r = q.cd / laminar_plate_cd(q.re)
    a.hist(r[r < 1], b, color=ORANGE, label=f"impossible: {(r < 1).sum():,} rows"); a.hist(r[r >= 1], b, color=BLUE, label=f"possible: {(r >= 1).sum():,} rows")
    a.axvline(1, color=INK, lw=1); a.set_xscale("log"); a.set_xticks([0.3, 1, 3, 10, 30], ["0.3", "1", "3", "10", "30"]); a.minorticks_off(); a.set(title=n, ylabel="rows"); a.legend()
ax[1].set_xlabel("Cd divided by the flat-plate minimum, 2 × 1.328 / √Re"); save(fig, "02_impossible_drag.png")

# 3. CST: building blocks, sum, error
i = names.index("n0012"); k = K[i]
fig, ax = plt.subplots(1, 3, figsize=(12, 3.3))
for j in range(9):
    ax[0].plot(X, S[:NS, j], color=BLUE, lw=1.3, alpha=0.35 + 0.07 * j); ax[1].plot(X, S[:NS, j] * k[j], color=BLUE, lw=1.2, alpha=0.5)
ax[0].plot(X, S[:NS, 9], color=ORANGE, lw=1.6, label="nose term"); ax[0].plot(X, S[:NS, TE_U] * 0.1, color=AQUA, lw=1.6, label="tail height (× 0.1)"); ax[0].legend(fontsize=8.5)
ax[0].set_title("Fixed building blocks (one surface)")
ax[1].plot(X, S[:NS] @ k, color=INK, lw=2.2, label="their sum"); ax[1].legend(fontsize=8.5); ax[1].set_title("× NACA0012's coefficients")
err = 1e4 * np.sqrt(((K @ S.T - Y) ** 2).mean(1))
ax[2].hist(err, 50, color=BLUE); ax[2].set(title=f"Fit error, all {len(Y):,} airfoils", xlabel="RMS error (1/10,000 of chord)", ylabel="airfoils")
for a in ax[:2]: a.set_xlabel("x / chord")
save(fig, "03_cst.png")

# 4. split by family
fam = np.bincount(d["family"]); f = np.argsort(-fam)[4]; m = np.flatnonzero(d["family"] == f)
P = PCA(2).fit(Y); Z = P.transform(Y)
fig, ax = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [1.15, 1]})
for s, col, z, a in (("train", GREY, 8, 0.6), ("val", ORANGE, 14, 0.9), ("test", BLUE, 14, 0.9)):
    ax[0].scatter(*Z[split == s].T, s=z, color=col, alpha=a, lw=0, label=f"{ {'train': 'training', 'val': 'validation', 'test': 'test'}[s]}: {(split == s).sum():,}")
ax[0].legend(markerscale=1.6); ax[0].set(title="Every airfoil, placed by similarity (PCA of the 202 heights)",
          xlabel=f"direction 1 ({100 * P.explained_variance_ratio_[0]:.0f} % of variation)", ylabel=f"direction 2 ({100 * P.explained_variance_ratio_[1]:.0f} %)")
for j in m: foil(ax[1], Y[j], color=BLUE, lw=0.8, alpha=0.5)
ax[1].set_title(f"One family: {len(m)} airfoils, all in the { {'train': 'training', 'val': 'validation', 'test': 'test'}[split[m[0]]]} set")
save(fig, "04_split.png")

# 5. what a condition is: one airfoil's polars, and all airfoils at one operating point
fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.5)); re = 5e5
q = c[(air == i) & (c[:, 3] == re)]; q = q[np.argsort(q[:, 2])]
ax[0].plot(q[:, 2], q[:, 0], "o-", color=BLUE, ms=4); ax[0].set(title="NACA0012: lift", xlabel="angle of attack (deg)", ylabel="Cl")
ax[1].plot(q[:, 2], q[:, 1], "o-", color=BLUE, ms=4); ax[1].set(title="NACA0012: drag", xlabel="angle of attack (deg)", ylabel="Cd")
q = c[(c[:, 2] == 4) & (c[:, 3] == re) & (d["row_split"] == "train")]
ax[2].scatter(q[:, 0], q[:, 1], s=7, color=GREY, label=f"{len(q):,} training airfoils"); ax[2].scatter(0.8, 0.010, s=90, facecolor="none", edgecolor=BLUE, lw=2, label="example target")
ax[2].set(title="All airfoils at 4 degrees, Re 500,000", xlabel="Cl", ylabel="Cd", ylim=(0.003, 0.025)); ax[2].legend(fontsize=8.5)
save(fig, "05_conditions.png")

# 6. surrogate accuracy
t = d["row_split"] == "test"; p, _ = predict(rankers, Y[air[t]], c[t, 2], c[t, 3]); BAD = json.loads((RESULTS / "metrics.json").read_text())["worst_airfoil"]; odd = air[t] == names.index(BAD["name"])
fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.3))
for j, (a, n) in enumerate(zip(ax, ("Cl", "Cd"))):
    a.scatter(c[t, j][~odd], p[~odd, j], s=4, color=BLUE, alpha=0.35, lw=0, label=f"{(split == 'test').sum() - 1} other test airfoils"); a.scatter(c[t, j][odd], p[odd, j], s=14, color=ORANGE, label=f"{BAD['name']} ({100 * BAD['thickness']:.0f} % thick), largest error")
    lim = [c[t, j].min(), c[t, j].max()]; a.plot(lim, lim, color=INK, lw=1); a.set(xlabel=f"XFOIL {n}", ylabel=f"surrogate {n}", title=n)
ax[1].set_ylim(0, 0.26); ax[1].text(0.98, 0.02, f"{(p[:, 1] > 0.26).sum()} points lie above the chart", transform=ax[1].transAxes, ha="right", fontsize=8.5, color=INK2); ax[0].legend(markerscale=2)
save(fig, "06_surrogate_accuracy.png")

# 7. learning curves of the surrogates
fig, ax = plt.subplots(figsize=(7, 3.2))
for j in range(N_GUIDE + N_RANK):
    h = pd.read_csv(RESULTS / f"surrogate_{j}_history.csv")
    ax.plot(h.epoch, h.train_loss, color=GREY, lw=1.2, label="training" if j == 0 else None); ax.plot(h.epoch, h.val_loss, color=BLUE, lw=1.2, label="validation" if j == 0 else None)
ax.set_yscale("log"); ax.legend(); ax.set(title="Loss of the five surrogates", xlabel="epoch", ylabel="loss (scaled units)")
save(fig, "07_surrogate_training.png")

# 8. what z does and what the condition does
g = torch.Generator().manual_seed(4); z = torch.randn(1, LATENT, generator=g)
fig, ax = plt.subplots(1, 2, figsize=(12, 2.5), sharey=True)
A = generate(gen, 0.8, 0.010, 4, 5e5, 12, seed=1)
for y in A: foil(ax[0], y, color=BLUE, lw=1, alpha=0.6)
ax[0].set_title("Same target, 12 different z: many answers")
for cl, col in zip((0.3, 0.6, 0.9, 1.2), ("#a9cbf5", "#6ea8ec", "#257de0", "#0f4c94")):
    with torch.no_grad(): y = gen.decode(z, torch.tensor(condition(cl, 0.010, 4, 5e5))[None]).numpy()[0]
    foil(ax[1], y, color=col, lw=1.8, label=f"Cl {cl}")
ax[1].legend(fontsize=8, loc="upper right", labelspacing=0.2); ax[0].set_xlim(-0.03, 1.03); ax[1].set_xlim(-0.03, 1.25); ax[1].set_title("Same z, rising target lift: more curved")
save(fig, "08_z_and_condition.png")

# 9. what each geometry rule rejects. Random conditions make failures easier to find.
rng = np.random.default_rng(1); tr = np.flatnonzero(d["row_split"] == "train")
with torch.no_grad():
    B = gen.decode(torch.randn(6000, LATENT, generator=torch.Generator().manual_seed(0)), torch.tensor(condition(*c[rng.choice(tr, 6000)].T))).numpy()
rules = check(B); R = np.stack(list(rules.values())); alone = lambda n: np.flatnonzero(~rules[n] & (R.sum(0) == len(rules) - 1))
fig, ax = plt.subplots(1, 3, figsize=(12, 1.9), sharey=True)
for a, (n, title) in zip(ax, (("no_self_intersection", "Surfaces cross"), ("thickness_6_to_30pct", "Too thin (under 6 %)"), ("smooth", "Too many wiggles"))):
    j = alone(n)
    j = j if len(j) else np.flatnonzero(~rules[n])
    foil(a, B[j[0]], color=ORANGE, lw=1.6); a.set_title(f"{title}: {100 * (~rules[n]).mean():.1f} % of shapes")
save(fig, "09_rejected.png")

# 10. one request from start to finish
cl, cd, al = 0.8, 0.010, 4
V = generate(gen, cl, cd, al, 5e5, 200, 0); ok = np.logical_and.reduce(list(check(V).values())); W = V[ok]
o, pr, _ = rank(W, cl, cd, al, 5e5, rankers)
chk = pd.read_csv(FIGURES.parent / "designs/designs.csv") if (FIGURES.parent / "designs/designs.csv").exists() else None
fig = plt.figure(figsize=(12, 4.4)); gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1])
ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[:, 1]), fig.add_subplot(gs[1, 0])]
for y in V[ok][::3]: foil(ax[0], y, color=GREY, lw=0.6, alpha=0.6)
for y in V[~ok]: foil(ax[0], y, color=ORANGE, lw=1.2)
ax[0].set_title(f"1. Draw 200: {ok.sum()} valid (grey), {(~ok).sum()} rejected (orange)", fontsize=10)
ax[1].add_patch(plt.Rectangle((cl - 0.05, cd * 0.9), 0.1, cd * 0.2, color="#e9e9e9", zorder=0))
ax[1].scatter(*pr.T, s=10, color=GREY, label="valid shapes"); ax[1].scatter(*pr[o[:5]].T, s=34, color=BLUE, label="best five (surrogate)")
if chk is not None: ax[1].scatter(chk.cl_xfoil, chk.cd_xfoil, s=40, marker="x", color=INK, label="same five (XFOIL)")
ax[1].legend(fontsize=8); ax[1].set(xlabel="Cl", ylabel="Cd"); ax[1].set_title("2. Predict and rank (box = tolerance)", fontsize=10)
for y in W[o[:5]]: foil(ax[2], y, color=BLUE, lw=1.3, alpha=0.8)
ax[2].set_title("3. The best five", fontsize=10)
save(fig, "10_one_request.png")

# 11. ablation and ranking
M = json.loads((RESULTS / "metrics.json").read_text())["xfoil"]; S3 = ["full_s0", "full_s1", "full_s2"]
hit = lambda m, s: 100 * np.mean([M[f"{n}/{s}"]["hit_rate"][0] for n in (S3 if m == "full" else [m])])
fig, ax = plt.subplots(figsize=(9, 3.5)); L = [("Full model (3 runs)", "full"), ("No target-consistency loss", "noconsist_s0"), ("No adversarial loss", "noadv_s0"), ("Unguided sampling", "unguided")]
for r, (n, m) in enumerate(L[::-1]):
    v = hit(m, "ranked"); ax.barh(r + 0.19, v, 0.34, color=BLUE, label="best 3 after ranking" if r == 0 else None); ax.text(v + 1, r + 0.19, f"{v:.0f} %", va="center", fontsize=9)
    if m != "unguided":
        v = hit(m, "raw"); ax.barh(r - 0.19, v, 0.34, color=GREY, label="first 3 valid, no ranking" if r == 1 else None); ax.text(v + 1, r - 0.19, f"{v:.0f} %", va="center", fontsize=9)
ax.set_yticks(range(4), [n for n, _ in L[::-1]]); ax.tick_params(length=0); ax.set_xlim(0, 100); ax.set(title="Designs that XFOIL confirms, 60 ordinary targets", xlabel="hit rate (%)")
ax.legend(loc="lower right"); save(fig, "11_ablation.png")

# 12. flattering surrogate: same designs, two judges
x = pd.read_csv(RESULTS / "xfoil_checks.csv"); x = x[(x.method == "full_s0") & (x.stage == "ranked") & x.cl_xfoil.notna()]
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8), sharex=True, sharey=True)
for a, w, n in zip(ax, ("mlp", "xfoil"), ("Judged by the ranking surrogates", "Judged by XFOIL")):
    a.add_patch(plt.Rectangle((-0.05, -10), 0.1, 20, color="#e9e9e9", zorder=0))
    a.scatter(x[f"cl_{w}"] - x.cl_target, 100 * (x[f"cd_{w}"] / x.cd_target - 1), s=16, color=BLUE, alpha=0.7, lw=0); a.set(title=n, xlabel="miss in Cl")
ax[0].set_ylabel("miss in Cd (%)"); save(fig, "12_two_judges.png")

# 13. novelty and hard targets
e = np.load(FIGURES.parent / "data/eval_shapes.npz")["full_s0"]; T = Y[split == "train"]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8)); b = np.linspace(0, 0.012, 49)
for Q, col, n in ((e, BLUE, "generated shapes"), (Y[split == "test"], ORANGE, "real test airfoils")):
    dist = rms_distance(Q, T).min(1); ax[0].hist(dist, b, weights=np.full(len(dist), 100 / len(dist)), histtype="step", lw=2, color=col, label=n)
ax[0].axvline(NEAR_DUPLICATE_RMS, color=INK, lw=1, ls="--"); ax[0].text(NEAR_DUPLICATE_RMS + 1e-4, ax[0].get_ylim()[1] * 0.97, "near-copy limit", fontsize=8.5, color=INK2, va="top", backgroundcolor="white")
ax[0].legend(); ax[0].set(title="How far from the closest training airfoil", xlabel="RMS distance (chords)", ylabel="% of shapes")
h = pd.read_csv(RESULTS / "gap_checks.csv"); h = h[h.method == "full_s0"].groupby("target").agg(cl=("cl", "first"), cd=("cd", "first"), hit=("hit", "max"))
q = c[(d["row_split"] == "train") & (c[:, 2] >= 0) & (c[:, 2] <= 10)]; q = q[rng.choice(len(q), 6000, replace=False)]
ax[1].scatter(q[:, 0], q[:, 1], s=3, color="#dddddd", lw=0, label="training rows, 0 to 10 degrees")
ax[1].scatter(h.cl[~h.hit], h.cd[~h.hit], s=34, marker="x", color=ORANGE, label=f"hard target missed ({(~h.hit).sum()})"); ax[1].scatter(h.cl[h.hit], h.cd[h.hit], s=34, color=BLUE, label=f"hard target met ({h.hit.sum()})")
ax[1].set_yscale("log"); ax[1].set_yticks([0.005, 0.01, 0.02, 0.05, 0.1], ["0.005", "0.01", "0.02", "0.05", "0.1"]); ax[1].minorticks_off(); ax[1].set_ylim(0.0025, 0.6); ax[1].legend(fontsize=8.5, loc="upper left")
ax[1].set(title=f"Where the {len(h)} hard targets sit (shipped model)", xlabel="Cl", ylabel="Cd"); save(fig, "13_novelty_and_hard.png")

# 14. the drag correction: one airfoil, then every row
m = first.merge(new, on=["airfoil", "re", "alpha"], suffixes=("_first", "_new"))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for q, col, n in ((first, ORANGE, "started at -5 degrees"), (new, BLUE, "corrected: two runs agree")):
    e = q[(q.airfoil == "e387") & (q.re == 500000)].sort_values("alpha"); ax[0].plot(e.alpha, e.cd, "o-", ms=4, color=col, label=n)
ax[0].set(title="Airfoil e387 at Re 500,000", xlabel="angle of attack (deg)", ylabel="Cd", ylim=(0, None)); ax[0].legend()
low = m.cd_first < 0.9 * m.cd_new; g = np.array([0.002, 0.25])
ax[1].scatter(m.cd_new[~low], m.cd_first[~low], s=3, color=GREY, lw=0, label="the rest"); ax[1].scatter(m.cd_new[low], m.cd_first[low], s=3, color=ORANGE, lw=0, label=f"first drag over 10 % too low: {100 * low.mean():.1f} %")
ax[1].plot(g, g, color=INK, lw=1); ax[1].set(xscale="log", yscale="log", title=f"All {len(m):,} rows in both sets", xlabel="Cd, corrected", ylabel="Cd, started at -5 degrees")
for a in (ax[1].xaxis, ax[1].yaxis): a.set_major_locator(matplotlib.ticker.FixedLocator([0.003, 0.01, 0.03, 0.1])); a.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g")); a.set_minor_locator(matplotlib.ticker.NullLocator())
ax[1].legend(loc="upper left", markerscale=4); save(fig, "14_xfoil_start.png")
