"""The demo page with one more panel: Cl, Cd and Cm of the selected airfoil over a range of angles.

python airfoil_table.py              opens the page in the browser; close this window or press Ctrl+C to stop
The page is demo/airfoil_demo.html plus demo/table_panel.html, put together in memory; no file is changed.
A web page cannot start XFOIL, so this program listens on this computer only (127.0.0.1) and runs it for the page.

Every angle follows the rule that made the training labels (see point() in xfoil.py): solved on its own and in a
sweep from 0 degrees, with a sweep down from 15 degrees if those two disagree. Cm is about the quarter-chord point.
"""
import argparse
import json
import math
import os
import subprocess
import tempfile
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

import numpy as np

import xfoil
from config import NS, ROOT, laminar_plate_cd
from geometry import is_valid, write_dat

REYNOLDS = (300_000, 500_000, 800_000)      # the three in the training data
LOW, HIGH = -5, 15                          # the angles in the training data
STEPS = (0.5, 1.0, 2.0)
TIMEOUT_S = 60                              # longer than for one point: a sweep has up to 41 angles
_one_table_at_a_time = Lock()


def solve(y, re, angles):
    """{angle: (cl, cd, cm)} for the converged angles, solved in the given order in one XFOIL run."""
    cmd = ["PLOP", "G F", "", "LOAD a.dat", "PANE", "OPER", "VPAR", "N 9", "", "ITER 100",
           f"VISC {int(re)}", "PACC", "p.txt", ""]
    cmd += [f"ALFA {a:g}" for a in angles] + ["PACC", "", "QUIT", ""]
    env = dict(os.environ)
    if xfoil.NOFPE.exists() and os.name != "nt":
        env["LD_PRELOAD"] = str(xfoil.NOFPE)
    out = {}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        write_dat(Path(tmp) / "a.dat", y)
        try:
            subprocess.run([xfoil.EXE], input="\n".join(cmd).encode(), cwd=tmp, env=env, capture_output=True, timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            pass                            # keep the angles already written
        f = Path(tmp) / "p.txt"
        for line in f.read_text().splitlines() if f.exists() else []:
            try:                            # columns: alpha CL CD CDp CM ...
                v = [float(t) for t in line.split()[:5]]
                out[round(v[0], 2)] = (v[1], v[2], v[4])
            except (IndexError, ValueError):
                continue
    return out


def settle(alone, up, down, re):
    """The answer that two runs agree on, or None. Same rule as xfoil.point()."""
    runs = [alone, up] if xfoil._agree(alone, up) else [alone, up, down]
    pair = next((p for k, p in enumerate(runs) for q in runs[k + 1:] if xfoil._agree(p, q)), None)
    if pair is None or any(r and r[1] > 1.05 * pair[1] for r in runs):
        return None
    return pair if pair[1] >= laminar_plate_cd(re) else None


def table(y, re, first, last, step):
    """[(angle, (cl, cd, cm) or None)] from first to last."""
    wanted = [round(first + k * step, 2) for k in range(int((last - first) / step + 1e-9) + 1)]
    h = min(step, 1.0)                      # sweeps never step by more than 1 degree
    grid = lambda a, b: [round(a + math.copysign(h, b - a) * k, 2) for k in range(int(round(abs(b - a) / h)) + 1)]
    jobs = [grid(0, max(last, 0)), grid(0, min(first, 0)), [5, 4, 3, 2, 1, 0]] + [[a] for a in wanted]
    with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) - 1)) as ex:
        right, left, to_zero, *single = ex.map(lambda j: solve(y, re, j), jobs)
    up = {**left, **right, 0.0: to_zero.get(0.0)}
    alone = {a: s.get(a) for a, s in zip(wanted, single)}
    unsure = [a for a in wanted if not xfoil._agree(alone[a], up.get(a))]
    down = solve(y, re, grid(HIGH, min(unsure))) if unsure else {}
    return [(a, settle(alone[a], up.get(a), down.get(a), re)) for a in wanted]


def read_request(raw):
    """Check what the page sent, so that only a valid shape and allowed settings reach XFOIL."""
    q = json.loads(raw)
    y = np.array(q["y"], dtype=float)
    re, first, last, step = int(q["re"]), float(q["first"]), float(q["last"]), float(q["step"])
    if y.shape != (2 * NS,) or not np.isfinite(y).all() or not is_valid(y[None])[0]:
        raise ValueError("this is not a valid airfoil shape")
    if re not in REYNOLDS or step not in STEPS:
        raise ValueError("unknown Reynolds number or step")
    if not LOW <= first <= last <= HIGH or first % 0.5 or last % 0.5 or (step >= 1 and first % 1):
        raise ValueError(f"angles must run upwards between {LOW} and {HIGH} degrees, in half degrees with step 0.5 and from a whole degree otherwise")
    return y, re, first, last, step


def build_page():
    page = (ROOT / "demo/airfoil_demo.html").read_text(encoding="utf-8")
    panel, script = (ROOT / "demo/table_panel.html").read_text(encoding="utf-8").split("<!--SCRIPT-->")
    for mark, new in (("</div></div></main>", "</div></div>" + panel + "</main>"), ("\nshow()}\n</script>", "\nshow();" + script + "}\n</script>")):
        if page.count(mark) != 1:
            raise RuntimeError("demo/airfoil_demo.html has changed, so the table cannot be added to it")
        page = page.replace(mark, new)
    return page.encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    page = b""

    def reply(self, code, body, kind="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def from_this_page(self):               # other web sites must not be able to use it
        host = f"127.0.0.1:{self.server.server_port}"
        return self.headers.get("Host") == host and self.headers.get("Origin", "http://" + host) == "http://" + host

    def do_GET(self):
        ok = self.from_this_page() and self.path == "/"
        self.reply(200 if ok else 404, self.page if ok else b"{}", "text/html" if ok else "application/json")

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        if not self.from_this_page() or self.path != "/table" or not 0 < size < 20_000:
            return self.reply(404, b"{}")
        try:
            q = read_request(self.rfile.read(size))
        except (ValueError, KeyError, TypeError) as e:
            return self.reply(400, json.dumps({"error": str(e)}).encode())
        if not xfoil.available():
            return self.reply(503, json.dumps({"error": "XFOIL was not found. Put xfoil.exe in the project's xfoil folder."}).encode())
        with _one_table_at_a_time:
            rows = table(*q)
        self.reply(200, json.dumps({"rows": [[a, *(r or (None, None, None))] for a, r in rows]}).encode())

    def log_message(self, *args):
        pass


def make_server():
    Handler.page = build_page()
    return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--no-browser", action="store_true", help="only print the address")
    a = p.parse_args()
    server = make_server()
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"The page is at {url}" + ("" if xfoil.available() else "\nXFOIL was not found, so the table will stay empty."), flush=True)
    print("Keep this window open while you use the page. Close it to stop.", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
