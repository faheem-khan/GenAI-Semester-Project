"""The prototype: ask for lift and drag, get ranked airfoils.

python design.py --cl 0.8 --cd 0.010 --alpha 4 --re 500000 --top 5 --xfoil
Writes the chosen shapes as .dat files plus a picture and a table to ../designs/.
"""
import argparse

import numpy as np

from config import ROOT, ROUNDS
from geometry import is_valid, write_dat
from models import condition, generate, load_generator, load_surrogates, predict


def target_miss(pred, cl, cd):
    """Distance from the target: 0.05 in lift counts as much as 10 % in drag."""
    pred = np.atleast_2d(pred)
    return np.hypot((pred[:, 0] - cl) / 0.05, np.log(pred[:, 1] / cd) / np.log(1.1))


def rank(Y, cl, cd, alpha, re, surrogates):
    """Order shapes by predicted miss plus a penalty where the surrogates disagree with each other."""
    pred, spread = predict(surrogates, Y, alpha, re)
    doubt = np.hypot(spread[:, 0] * 0.5 / 0.05, spread[:, 1] * 0.6 / np.log(1.1))
    return np.argsort(target_miss(pred, cl, cd) + doubt), pred, doubt


def design(gen, surrogates, cl, cd, alpha, re, n=200, top=5, seed=0):
    Y = generate(gen, cl, cd, alpha, re, n, seed)
    ok = is_valid(Y)
    V = Y[ok]
    if not len(V):
        return dict(shapes=V, pred=np.empty((0, 2)), doubt=np.empty(0), n_valid=0, candidates=Y, valid=ok)
    o, pred, doubt = rank(V, cl, cd, alpha, re, surrogates)
    o = o[:top]
    return dict(shapes=V[o], pred=pred[o], doubt=doubt[o], n_valid=int(ok.sum()), candidates=Y, valid=ok)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cl", type=float, default=0.8); p.add_argument("--cd", type=float, default=0.010)
    p.add_argument("--alpha", type=int, default=4); p.add_argument("--re", type=float, default=5e5)
    p.add_argument("--n", type=int, default=200); p.add_argument("--top", type=int, default=5)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--xfoil", action="store_true")
    a = p.parse_args()
    if not (3e5 <= a.re <= 8e5 and 0 <= a.alpha <= 10):
        print("warning: outside the evaluated range (alpha 0..10, Re 3e5..8e5)")
    r = design(load_generator(ROUNDS[2][0]), load_surrogates(ROUNDS[2][1]),
               a.cl, a.cd, a.alpha, a.re, a.n, a.top, a.seed)
    print(f"{r['n_valid']} of {a.n} generated shapes pass the geometry checks")
    check = [None] * len(r["shapes"])
    if a.xfoil:
        import xfoil
        if xfoil.available():
            check = xfoil.points([(y, a.alpha, a.re) for y in r["shapes"]])
        else:
            print("XFOIL not found: set XFOIL_EXE to the path of xfoil.exe")
    out = ROOT / "designs"; out.mkdir(exist_ok=True)
    lines = ["rank,cl_mlp,cd_mlp,l_over_d_mlp,cl_xfoil,cd_xfoil"]
    for i, (y, q, x) in enumerate(zip(r["shapes"], r["pred"], check), 1):
        write_dat(out / f"design_{i}.dat", y, f"design_{i}")
        lines.append(f"{i},{q[0]:.4f},{q[1]:.5f},{q[0] / q[1]:.1f}," + (f"{x[0]:.4f},{x[1]:.5f}" if x else ","))
    (out / "designs.csv").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from geometry import outline
    fig, ax = plt.subplots(figsize=(9, 3.5))
    for i, y in enumerate(r["shapes"], 1):
        ax.plot(*outline(y).T, lw=1.5, label=f"design {i}")
    ax.set_aspect("equal"); ax.legend(ncol=5, fontsize=8); ax.set_xlabel("x / chord"); ax.set_ylabel("y / chord")
    ax.set_title(f"Target Cl {a.cl}, Cd {a.cd} at {a.alpha} deg, Re {a.re:.0f}")
    fig.tight_layout(); fig.savefig(out / "designs.png", dpi=150)
    print("saved to", out)


if __name__ == "__main__":
    main()
