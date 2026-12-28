"""Install the packages of requirements.txt one after another, with a progress bar. Called by the .bat files.

python src/install.py     installs into the Python that runs it. Everything pip says goes to install_log.txt.
"""
import re
import subprocess
import sys
from pathlib import Path

from progress import Bar

ROOT = Path(__file__).resolve().parent.parent
needs = [line.strip() for line in (ROOT / "requirements.txt").read_text().splitlines() if line.strip() and not line.startswith("#")]
log = ROOT / "install_log.txt"
with open(log, "w") as f, Bar("Installing packages", len(needs)) as bar:
    for n, need in enumerate(needs):
        name = re.split("[<>=]", need)[0]
        bar.to(n, name + (" (largest)" if name == "torch" else ""))
        # --no-compile skips preparing thousands of files that this project never uses, which is slow on Windows
        code = subprocess.run([sys.executable, "-m", "pip", "install", "--no-compile", "--disable-pip-version-check", need], stdout=f, stderr=f).returncode
        if code:
            break
    else:
        bar.to(len(needs), "done")
if code:
    print("\n".join(log.read_text(errors="replace").splitlines()[-12:]))
    sys.exit(f"Installing {need} failed. The full messages are in {log}")
