"""Live demonstration with the saved networks. Takes under a minute.

python live_demo.py                                    the default target
python live_demo.py --cl 0.8 --cd 0.010 --alpha 4      another target
python live_demo.py --train                            also trains a small generator live, to show learning
Works without XFOIL, but then the last check is skipped.
"""
import argparse
import csv
import subprocess
import sys
import time
import webbrowser

import xfoil
from config import RESULTS, ROOT, SRC, ROUNDS
from design import design
from models import load_data, load_generator, load_surrogates

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--cl", type=float, default=1.2); p.add_argument("--cd", type=float, default=0.012)
p.add_argument("--alpha", type=int, default=6); p.add_argument("--re", type=float, default=5e5)
p.add_argument("--round", type=int, choices=ROUNDS, default=2, help="1 = the networks before the second training round")
p.add_argument("--train", action="store_true"); p.add_argument("--no-window", action="store_true", help="save the picture only")
a = p.parse_args()

d = load_data()
print(f"1. Data: {len(d['Y']):,} real airfoils, {len(d['row_cond']):,} XFOIL results")
if a.train:
    print("2. Training a small generator for 600 of the 9,000 steps ...", flush=True)
    subprocess.run([sys.executable, "03_train_generator.py", "--name", "livedemo", "--steps", "600"], cwd=SRC, check=True)
    h = list(csv.DictReader(open(RESULTS / "cvaegan_livedemo_s0_history.csv")))
    print(f"   predicted miss from the target: {h[0]['consistency']} after 100 steps, {h[-1]['consistency']} after 600. Below, the saved full training is used.")

name, judges = ROUNDS[a.round]
gen, rankers = load_generator(name), load_surrogates(judges)
t0 = time.time()
r = design(gen, rankers, a.cl, a.cd, a.alpha, a.re, top=5)
print("2. Loaded the trained networks" + (" (after round 1 only)" if a.round == 1 else ""))
print(f"3. Asked for Cl {a.cl}, Cd {a.cd} at {a.alpha} degrees, Re {a.re:,.0f}")
print(f"   Drew 200 shapes, {r['n_valid']} valid, ranked in {time.time() - t0:.2f} s")
has = xfoil.available()
answers = xfoil.points([(y, a.alpha, a.re) for y in r["shapes"]]) if has else [None] * len(r["shapes"])
print("4. Best five" + ("" if has else " (XFOIL not found, so its columns are empty)"))
print("   design | network Cl, Cd    L/D | XFOIL Cl, Cd    | within tolerance")
for k, (q, x) in enumerate(zip(r["pred"], answers), 1):
    ok = x and abs(x[0] - a.cl) <= 0.05 and abs(x[1] / a.cd - 1) <= 0.10
    print(f"   {k:6d} | {q[0]:.3f}, {q[1]:.5f} {q[0] / q[1]:5.0f} | " + (f"{x[0]:.3f}, {x[1]:.5f} | {'yes' if ok else 'no'}" if x else "no answer       |"))

import matplotlib
if a.no_window:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from geometry import outline
fig, axs = plt.subplots(len(r["shapes"]), 1, figsize=(7, 1.4 * len(r["shapes"])), sharex=True, sharey=True, squeeze=False)
for k, (ax, y) in enumerate(zip(axs[:, 0], r["shapes"]), 1):
    ax.fill(*outline(y).T, color="#dbe9fb"); ax.plot(*outline(y).T, color="#257de0"); ax.set_aspect("equal"); ax.set_title(f"design {k}", fontsize=9, loc="left")
fig.suptitle(f"Target Cl {a.cl}, Cd {a.cd} at {a.alpha} degrees"); fig.tight_layout()
(ROOT / "designs").mkdir(exist_ok=True); fig.savefig(ROOT / "designs/live_demo.png", dpi=130)
print("5. Picture saved as designs/live_demo.png")
if not a.no_window:
    webbrowser.open((ROOT / f"demo/airfoil_demo{'_round1' if a.round == 1 else ''}.html").as_uri())
    print("   The interactive page is opening in your browser. Close the picture window to finish.")
    plt.show()
