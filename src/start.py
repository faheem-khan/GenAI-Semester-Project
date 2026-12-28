"""The menu behind START_HERE.bat. Linux or macOS: python src/start.py"""
import subprocess
import sys

from config import ROOT, SRC

MENU = """
==============================================================================
  Airfoils on request with a conditional VAE-GAN
==============================================================================
  1  SHORT CHECK (recommended)                               about 4 minutes
     Tests the saved final model with XFOIL, then trains a small model
  2  Saved final model, all three training runs              about 2 minutes
     Repeats the main result: 93 % on average
  3  FULL TRAINING from zero                                 2 to 7 hours
     Trains every network again in a separate folder and repeats the test
  4  Demo page: ask for lift and drag, see new airfoils      opens a browser
  5  Automatic tests                                         about 1 minute
  0  Exit
"""


def run(*command, cwd=SRC):
    try:
        return subprocess.run([sys.executable, *command], cwd=cwd).returncode
    except KeyboardInterrupt:
        print("\nStopped.")


def full():
    print("\nThis takes about 2 hours on a fast computer and an estimated 4 to 7 hours on a laptop.")
    print("The saved models and results are not changed.")
    if (ROOT / "full_run").exists():
        print("The folder full_run from an earlier full training will be deleted first.")
    if input("Type yes to start: ").strip().lower() == "yes":
        run("full_run.py")


CHOICES = {"1": lambda: run("quick_check.py"), "2": lambda: run("quick_check.py", "--part", "A", "--all-runs"), "3": full,
           "4": lambda: run("airfoil_table.py"), "5": lambda: run("-m", "pytest", "-q", "tests", cwd=ROOT)}

while True:
    print(MENU)
    try:
        choice = input("Type a number and press Enter: ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if choice == "0":
        break
    if choice in CHOICES:
        CHOICES[choice]()
        try:
            input("\nPress Enter to go back to the menu.")
        except (EOFError, KeyboardInterrupt):
            break
    else:
        print("Please type one of the numbers in the list.")
