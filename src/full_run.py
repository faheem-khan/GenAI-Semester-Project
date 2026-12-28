"""Train everything from zero and repeat the final test, in a separate folder, so no saved model or result is touched.

python full_run.py
Copies the code and the dataset (not the trained networks) to the folder full_run/, then runs run_all.py there: round 1
(real airfoils), round 2 (plus generated airfoils marked by XFOIL) and the test on the held-out targets. Needs XFOIL.
About 2 hours on 4 fast cores under Linux; a laptop needs longer (estimate: 4 to 7 hours).
All messages go to full_run/log.txt, the new tables to full_run/results/FINAL_RESULTS.md.
"""
import json
import os
import shutil
import subprocess
import sys
import time

import xfoil
from config import ROOT
from progress import Bar

COPY = ROOT / "full_run"
# rough minutes of each step on 4 cores, in the order of run_all.py; they only set how far the bar moves
MINUTES = {"--from 2": [3, 13, 7, 7, 3, 1, 1, 1, 1], "--round2": [25, 3, 35, 7, 18, 1, 1, 1]}


def prepare():
    if COPY.exists():
        shutil.rmtree(COPY)
    skip = shutil.ignore_patterns("__pycache__")
    for folder in ("src", "demo", "xfoil", "results/before_correction"):
        if (ROOT / folder).exists():
            shutil.copytree(ROOT / folder, COPY / folder, ignore=skip)
    (COPY / "data").mkdir()
    shutil.copy(ROOT / "data/dataset.npz", COPY / "data/dataset.npz")


def rates(root):
    d = json.loads((root / "results/v2/test.json").read_text())
    return [100 * d[f"typical/ranked/{m}"]["hit_rate"] for m in ("version1", "version2")]


def main():
    if not xfoil.available():
        sys.exit("The full training needs XFOIL. See xfoil/README.md.")
    prepare()
    print(f"Everything happens in {COPY}\nKeep the computer awake and this window open. Press Ctrl+C to stop.\n", flush=True)
    t0, before, everything = time.time(), 0, sum(map(sum, MINUTES.values()))
    with open(COPY / "log.txt", "w", encoding="utf-8") as log, Bar("Training from zero", everything) as bar:
        for option, minutes in MINUTES.items():
            job = subprocess.Popen([sys.executable, "run_all.py", *option.split()], cwd=COPY / "src", stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                   env={**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg"})
            finished = 0
            bar.to(before, "round 1" if option != "--round2" else "round 2")
            for line in job.stdout:
                log.write(line); log.flush()
                if line.startswith(("step ", "skipped ")) and ("finished in" in line or line.startswith("skipped ")):
                    finished += 1; bar.to(before + sum(minutes[:finished]))
            if job.wait():
                break
            before += sum(minutes)
        else:
            bar.to(everything, "done")
    if job.returncode:
        print("".join(open(COPY / "log.txt", encoding="utf-8").readlines()[-12:]))
        sys.exit(f"The training stopped. All messages are in {COPY / 'log.txt'}")
    new, saved = rates(COPY), rates(ROOT)
    print(f"\nFinished after {(time.time() - t0) / 3600:.1f} hours. Designs that XFOIL confirms on the 60 test targets, mean of three training runs:")
    for name, a, b in zip(("after round 1", "final model"), new, saved):
        print(f"  {name:<14} {a:.0f} % now, {b:.0f} % in the saved results")
    print("A new training never gives exactly the same networks, so a few points of difference are normal.")
    print(f"All tables: {COPY / 'results/FINAL_RESULTS.md'}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nThe unfinished training is in the folder full_run. The saved results are unchanged.")
