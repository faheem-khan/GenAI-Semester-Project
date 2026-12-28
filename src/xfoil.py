"""XFOIL as an independent judge of a shape at one operating point.

Same settings as the training labels: Ncrit 9, 100 iterations, free transition,
1 deg steps. Every point is solved from two different starting angles, see point().
Linux: `apt install xfoil` and `gcc -shared -fPIC -o src/nofpe.so src/nofpe.c`
(stops the Ubuntu build crashing on harmless floating-point warnings).
Windows: put xfoil.exe in the project's xfoil folder, or set XFOIL_EXE to its path. nofpe is not needed there.
"""
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from config import ROOT, XFOIL_TIMEOUT_S, laminar_plate_cd
from geometry import write_dat

_local = ROOT / "xfoil/xfoil.exe"
if not _local.exists():                       # or use the copy in a genai_airfoil folder beside this one
    _local = ROOT.parent / "genai_airfoil/xfoil/xfoil.exe"
EXE = os.environ.get("XFOIL_EXE") or (str(_local) if os.name == "nt" and _local.exists() else "xfoil")
NOFPE = Path(__file__).with_name("nofpe.so")


def available():
    return shutil.which(EXE) is not None


def polar(y, re, alpha, start=0):
    """{alpha: (cl, cd)} for the converged angles from start to alpha, in that order."""
    last = int(round(alpha)); step = 1 if last >= start else -1
    cmd = ["PLOP", "G F", "", "LOAD a.dat", "PANE", "OPER", "VPAR", "N 9", "", "ITER 100",
           f"VISC {int(re)}", "PACC", "p.txt", ""]
    cmd += [f"ALFA {a}" for a in range(start, last + step, step)] + ["PACC", "", "QUIT", ""]
    env = dict(os.environ)
    if NOFPE.exists() and os.name != "nt":
        env["LD_PRELOAD"] = str(NOFPE)
    with tempfile.TemporaryDirectory() as tmp:
        write_dat(Path(tmp) / "a.dat", y)
        try:
            subprocess.run([EXE], input="\n".join(cmd).encode(), cwd=tmp, env=env,
                           capture_output=True, timeout=XFOIL_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            pass                                   # keep the angles already written
        f = Path(tmp) / "p.txt"
        out = {}
        for line in (f.read_text().splitlines() if f.exists() else []):
            p = line.split()
            try:
                out[round(float(p[0]), 2)] = (float(p[1]), float(p[2]))
            except (IndexError, ValueError):
                continue
    return out


def point(y, alpha, re):
    """(cl, cd) that two different XFOIL runs agree on, or None. The same rules made the labels (labels/settle_labels.py).

    XFOIL can settle on a wrong solution, usually with too little drag, depending on where it starts. So each point
    is solved starting at the wanted angle and again stepping up from 0 degrees. If the two drags differ by more than
    5 %, or only one run converged, a third run steps down from 15 degrees. At least two must agree, and the answer is
    refused if the remaining run gives more drag. Drag below the flat-plate minimum is refused too.
    """
    a, near = round(float(alpha), 2), int(round(alpha))
    runs = [polar(y, re, alpha, near).get(a), polar(y, re, alpha, 0 if near else 5).get(a)]
    if not _agree(*runs):
        runs.append(polar(y, re, alpha, 15).get(a))
    pair = next((p for k, p in enumerate(runs) for q in runs[k + 1:] if _agree(p, q)), None)
    if pair is None or any(r and r[1] > 1.05 * pair[1] for r in runs):
        return None
    return pair if pair[1] >= laminar_plate_cd(re) else None


def _agree(p, q):
    return bool(p and q) and abs(p[1] - q[1]) <= 0.05 * min(p[1], q[1])


def points(jobs, workers=os.cpu_count(), tick=None):
    """Run many (y, alpha, re) jobs in parallel. tick() is called after each one, for a progress bar."""
    def one(job):
        answer = point(*job)
        if tick:
            tick()
        return answer
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, jobs))
