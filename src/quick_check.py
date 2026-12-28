"""Short check of the whole project, for a reader with little time. One command, no saved result is changed.

python quick_check.py              part A and part B
python quick_check.py --part A     only the saved final model
python quick_check.py --part B     only the small model trained from zero

Part A  loads the saved final networks, draws and ranks designs for the 60 test targets again, and asks XFOIL what they
        really do. This checks the main result, because nothing but the training is taken from the saved files.
        --all-runs repeats it for all three training runs (three times the XFOIL work).
Part B  trains a small version from random weights: 3 prediction networks for 12 of 60 epochs and one generator for 1,500 of
        9,000 steps, on the included data. It shows that the training code works. It is weaker than the full model.
Without XFOIL, part A compares the new designs with the saved ones and uses the saved XFOIL answers; part B is judged
only by the networks, which is not proof. Files go to results/quick/ and models/*quick*.
"""
import argparse
import csv
import subprocess
import sys
import threading
import time

print("Starting. The first start can take a minute ...", flush=True)      # before the slow imports
import numpy as np
import pandas as pd

import xfoil
from config import RESULTS, SRC
from design import design
from models import load_generator, load_surrogates
from progress import Bar

SAVED_RUNS = {0: "relabel_s0", 1: "relabel_s1", 2: "relabel_s2"}
T = pd.read_csv(RESULTS / "test_targets.csv")[["cl", "cd", "alpha", "re"]].to_numpy()
saved = pd.read_csv(RESULTS / "v2/test_checks.csv")
saved = saved[(saved.method == "version2") & (saved.kind == "typical") & (saved.stage == "ranked")]


def hit(answer, cl, cd):
    return bool(answer) and abs(answer[0] - cl) <= 0.05 and abs(answer[1] / cd - 1) <= 0.10


def three_best(gen, judges):
    """The three best designs for each of the 60 test targets: shapes, targets and the networks' own predictions."""
    out = []
    for t, (cl, cd, al, re) in enumerate(T):
        r = design(gen, judges, cl, cd, al, re, top=3, seed=t)
        out += [(y, t, k, cl, cd, al, re, *p) for k, (y, p) in enumerate(zip(r["shapes"], r["pred"]))]
    return out


def ask_xfoil(rows):
    lock = threading.Lock()
    with Bar(f"XFOIL checks {len(rows)} designs", len(rows)) as bar:
        def tick():
            with lock:
                bar.step()
        return xfoil.points([(r[0], r[5], r[6]) for r in rows], tick=tick)


def train(label, commands):
    """Run training scripts side by side and show their common progress. Their other messages are shown only if one fails."""
    jobs = [subprocess.Popen([sys.executable, *c, "--progress"], cwd=SRC, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for c in commands]
    share, said = [0.0] * len(jobs), [[] for _ in jobs]
    with Bar(label, 1000) as bar:
        def listen(i):
            for line in jobs[i].stdout:
                if line.startswith("PROGRESS"):
                    share[i] = int(line.split()[1]) / int(line.split()[2]); bar.to(int(1000 * sum(share) / len(share)))
                else:
                    said[i].append(line)
        threads = [threading.Thread(target=listen, args=(i,)) for i in range(len(jobs))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        failed = [i for i, j in enumerate(jobs) if j.wait()]
        if not failed:
            bar.to(1000)
    if failed:
        sys.exit("".join(said[failed[0]]) + f"{label} failed")


def save(name, rows, answers):
    folder = RESULTS / "quick"; folder.mkdir(exist_ok=True)
    pd.DataFrame([(*r[1:], *(x or (np.nan, np.nan)), hit(x, r[3], r[4])) for r, x in zip(rows, answers)],
                 columns=["target", "design", "cl_asked", "cd_asked", "alpha", "re", "cl_net", "cd_net", "cl_xfoil", "cd_xfoil", "hit"]
                 ).to_csv(folder / f"{name}.csv", index=False)


def part_a(runs, has_xfoil):
    print("\nPART A. The saved final model on the 60 test targets, three designs each", flush=True)
    judges, rates = load_surrogates(("v2_2", "v2_3", "v2_4")), []
    for run in runs:
        t0 = time.time()
        rows = three_best(load_generator(SAVED_RUNS[run]), judges)
        old = saved[saved.seed == run].sort_values(["target", "k"])
        same = len(old) == len(rows) and np.allclose([r[7:9] for r in rows], old[["cl_net", "cd_net"]], rtol=1e-3, atol=1e-4)
        print(f"  Run {run + 1}: drew {200 * len(T):,} shapes and picked {len(rows)} in {time.time() - t0:.0f} s. "
              f"{'The same designs as' if same else 'Not exactly the same designs as'} in the saved results.", flush=True)
        if has_xfoil:
            answers = ask_xfoil(rows); save(f"part_a_run{run + 1}", rows, answers)
            rates.append(np.mean([hit(x, r[3], r[4]) for r, x in zip(rows, answers)]))
            print(f"  Run {run + 1}: XFOIL confirms {100 * rates[-1]:.0f} % of the {len(rows)} designs (saved result: {100 * old.hit.mean():.0f} %), {time.time() - t0:.0f} s", flush=True)
        else:
            print(f"  Run {run + 1}: XFOIL not found. Its saved answers for these designs give {100 * old.hit.mean():.0f} %.", flush=True)
    return np.mean(rates) if rates else None


def train_small():
    extra = ["--extra", "generated_labels.npz"]
    train("Training 3 predictors", [["02_train_surrogate.py", "--id", str(i), "--epochs", "12", "--tag", "quick_", *extra] for i in range(3)])
    train("Training the generator", [["03_train_generator.py", "--name", "quick", "--steps", "1500", "--beta", "0.15", "--cons", "1.0",
                    "--guides", "quick_0", "--threads", "2", *extra]])
    h = list(csv.DictReader(open(RESULTS / "cvaegan_quick_s0_history.csv")))
    print(f"  Predicted miss from the target: {float(h[0]['consistency']):.3f} after 100 steps, "
          f"{float(h[-1]['consistency']):.3f} after {h[-1]['step']}", flush=True)


def part_b(has_xfoil):
    print("\nPART B. A small version trained from zero", flush=True)
    train_small()
    rows = three_best(load_generator("quick_s0"), load_surrogates(("quick_1", "quick_2")))
    if not has_xfoil:
        guess = np.mean([hit(r[7:9], r[3], r[4]) for r in rows])
        print(f"  XFOIL not found. By its own networks, {100 * guess:.0f} % of the designs would hit. That is not proof."); return None
    answers = ask_xfoil(rows); save("part_b", rows, answers)
    rate = np.mean([hit(x, r[3], r[4]) for r, x in zip(rows, answers)])
    print(f"  XFOIL confirms {100 * rate:.0f} % of {len(rows)} designs from the small model", flush=True)
    return rate


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", choices=("A", "B"), help="run only this part"); p.add_argument("--all-runs", action="store_true")
    a = p.parse_args()
    t0, has = time.time(), xfoil.available()
    print("XFOIL:", "found" if has else "NOT FOUND, see the README. The check continues without it.")
    ra = part_a((0, 1, 2) if a.all_runs else (0,), has) if a.part != "B" else None
    rb = part_b(has) if a.part != "A" else None
    print(f"\nSUMMARY after {(time.time() - t0) / 60:.1f} minutes. A hit is within 0.05 in Cl and 10 % in Cd, by XFOIL.")
    if ra is not None:
        print(f"  Saved final model, checked now    {100 * ra:.0f} %   (reported: 93 %, the mean of three runs: 94, 93 and 92 %)")
    if rb is not None:
        print(f"  Small model, trained now          {100 * rb:.0f} %   (lower is expected: it has a fraction of the training)")


if __name__ == "__main__":
    main()
