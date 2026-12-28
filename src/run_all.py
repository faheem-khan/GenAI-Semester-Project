"""Run the whole project from raw data to demo page, in order, and time every step.

python run_all.py              round 1, steps 1 to 7 (about 35 minutes on 4 CPU cores)
python run_all.py --round2     only the second training round and the final test, steps 9 to 13 (about 90 minutes)
python run_all.py --from 4     start at a later step, using the files already saved
Steps 1 and 4c need the outlines folder (BENCHMARK_DIR) and are skipped if it is missing; data/dataset.npz is included.
Steps 2b, 4, 4b, 5, 9, 10 and 11 need XFOIL.
"""
import argparse
import importlib.util
import subprocess
import sys
import time
from pathlib import Path

import xfoil
from config import BENCHMARK_DIR, ROOT

SRC = Path(__file__).resolve().parent
STEPS = [                                     # (number, commands that may run side by side)
    (1, ["01_prepare_data.py"]),
    (2, [f"02_train_surrogate.py --id {i}" for i in range(5)]),
    (2, ["02b_tune.py"]),
    (3, ["03_train_generator.py --seed 0", "03_train_generator.py --seed 1", "03_train_generator.py --seed 2",
         "03_train_generator.py --name noconsist --cons 0", "03_train_generator.py --name noadv --adv 0"]),
    (4, ["04_generate_and_check.py"]), (4, ["04b_gap_targets.py"]), (4, ["04c_old_filter.py"]),
    (5, ["05_evaluate.py"]), (6, ["06_figures_and_report.py"]), (7, ["07_build_demo.py --round 1"]),
]
EXTRA = "--extra generated_labels.npz"
STEPS_ROUND2 = [
    (9, ["09_label_generated.py"]), (9, [f"02_train_surrogate.py --id {i} {EXTRA}" for i in range(5)]),
    (10, ["10_compare_versions.py"]), (11, [f"03_train_generator.py --name {n} --seed {s} {o}" for n, o in (("noadv", "--adv 0"), ("noconsist", "--cons 0")) for s in (1, 2)]),
    (11, ["11_test_version2.py --again"]), (12, ["12_report_version2.py"]), (13, ["13_final_figures.py"]), (12, ["07_build_demo.py"]),
]
p = argparse.ArgumentParser(); p.add_argument("--from", dest="start", type=int, default=1)
p.add_argument("--round2", action="store_true")
p.add_argument("--parallel", type=int, default=4); a = p.parse_args()
log = ROOT / "results/run_all_log.txt"
log.write_text("")


def say(text):
    print(text, flush=True)
    with open(log, "a") as f:
        f.write(text + "\n")


for number, commands in STEPS_ROUND2 if a.round2 else STEPS:
    if number < a.start:
        continue
    if commands[0].startswith(("01", "04c")) and not BENCHMARK_DIR.exists():
        say(f"skipped {commands[0]}: {BENCHMARK_DIR} not found"); continue
    if commands[0].startswith("04c") and importlib.util.find_spec("aerosandbox") is None:
        say("skipped 04c_old_filter.py: aerosandbox not installed"); continue
    if commands[0].startswith(("02b", "04_", "04b", "05", "09", "10", "11")) and not xfoil.available():
        sys.exit("XFOIL not found: set XFOIL_EXE to its path, then use --from 4")
    t0 = time.time()
    for i in range(0, len(commands), a.parallel):
        jobs = [subprocess.Popen([sys.executable, *c.split()], cwd=SRC) for c in commands[i:i + a.parallel]]
        if any([j.wait() for j in jobs]):
            sys.exit(f"step {number} failed: {commands[i:i + a.parallel]}")
    say(f"step {number}: {commands[0].split()[0]} x{len(commands)} finished in {time.time() - t0:.0f} s")
