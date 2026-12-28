import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import airfoil_table as at
import xfoil
from geometry import X

needs_xfoil = pytest.mark.skipif(not xfoil.available(), reason="XFOIL not installed")


def naca0012():
    t = 0.6 * (0.2969 * np.sqrt(X) - 0.1260 * X - 0.3516 * X**2 + 0.2843 * X**3 - 0.1036 * X**4)
    return np.concatenate([t, -t])


def ask(**change):
    return json.dumps({"y": naca0012().tolist(), "re": 500000, "first": -4, "last": 4, "step": 1} | change)


def test_only_allowed_settings_reach_xfoil():
    assert at.read_request(ask())[1:] == (500000, -4.0, 4.0, 1.0)
    for bad in ({"re": 400000}, {"first": -6}, {"last": 16}, {"first": 5}, {"step": 0.1}, {"y": [0.0] * 202}, {"y": [1.0]}, {"first": float("nan")}):
        with pytest.raises(ValueError):
            at.read_request(ask(**bad))


@needs_xfoil
def test_table_agrees_with_the_projects_own_check_and_is_symmetric():
    rows = dict(at.table(naca0012(), 500000, -4, 4, 1))
    assert list(rows) == list(range(-4, 5))
    for a in (0, 2, 4):
        assert rows[a][:2] == pytest.approx(xfoil.point(naca0012(), a, 500000), rel=1e-6, abs=1e-6)
    for a in (2, 4):                        # a symmetric airfoil: lift and moment change sign, drag does not
        (l1, d1, m1), (l2, d2, m2) = rows[a], rows[-a]
        assert l1 == pytest.approx(-l2, abs=0.01) and d1 == pytest.approx(d2, rel=0.03) and m1 == pytest.approx(-m2, abs=0.003)


@needs_xfoil
def test_page_and_server():
    server = at.make_server()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/"
    try:
        assert b'id="polar"' in urllib.request.urlopen(url).read()
        rows = json.load(urllib.request.urlopen(url + "table", ask(first=0, last=2).encode()))["rows"]
        assert [r[0] for r in rows] == [0, 1, 2] and all(len(r) == 4 for r in rows)
        with pytest.raises(urllib.error.HTTPError):     # another web site may not use it
            urllib.request.urlopen(urllib.request.Request(url + "table", ask().encode(), {"Origin": "http://example.com"}))
    finally:
        server.shutdown(); server.server_close()
