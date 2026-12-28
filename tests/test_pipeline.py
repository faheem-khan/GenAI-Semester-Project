import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import xfoil
from config import ROUNDS
from design import design, target_miss
from geometry import S, X, fit_cst, is_valid, outline, rms_distance, split_surfaces
from models import condition, load_data, load_generator, load_surrogates, predict, to_physical


@pytest.fixture(scope="module")
def data():
    return load_data()


def naca0012():
    t = 0.6 * (0.2969 * np.sqrt(X) - 0.1260 * X - 0.3516 * X**2 + 0.2843 * X**3 - 0.1036 * X**4)
    return np.concatenate([t, -t])


def test_no_family_crosses_the_split(data):
    for f in np.unique(data["family"]):
        assert len(set(data["split"][data["family"] == f])) == 1
    Y, s = data["Y"], data["split"]
    assert rms_distance(Y[s == "test"], Y[s == "train"]).min() >= 0.0015


def test_naca0012_is_held_out(data):
    near = rms_distance(naca0012(), data["Y"])[0]
    assert set(data["split"][near < 0.0015]) == {"test"}


def test_no_drag_below_laminar_plate(data):
    c = data["row_cond"]
    assert (c[:, 1] >= 2 * 1.328 / np.sqrt(c[:, 3]) * 0.9999).all()


def test_cst_round_trip_and_outline():
    y = naca0012()
    y2 = (fit_cst(y) @ S.T)[0]
    assert np.sqrt(((y - y2) ** 2).mean()) < 3e-4
    assert outline(y).shape == (201, 2) and np.allclose(split_surfaces(outline(y)), y)


def test_validity_rules_reject_bad_shapes():
    y = naca0012()
    assert is_valid(y)[0]
    assert not is_valid(-y)[0]                                    # surfaces crossed
    assert not is_valid(0.3 * y)[0]                               # too thin
    assert not is_valid(y + 0.004 * np.sin(40 * np.r_[X, X]))[0]  # wavy


def test_condition_scaling_round_trip():
    c = condition(0.8, 0.01, 4, 5e5)
    assert np.allclose(to_physical(c[:2]), [0.8, 0.01])


@pytest.mark.parametrize("round_", ROUNDS)
def test_design_is_valid_repeatable_and_near_target(round_):
    name, judges = ROUNDS[round_]
    g, s = load_generator(name), load_surrogates(judges)
    a, b = (design(g, s, 0.8, 0.010, 4, 5e5, top=3) for _ in range(2))
    assert np.array_equal(a["shapes"], b["shapes"]) and is_valid(a["shapes"]).all()
    assert target_miss(a["pred"], 0.8, 0.010).max() < 1.5


@pytest.mark.skipif(not xfoil.available(), reason="XFOIL not installed")
def test_xfoil_matches_stored_naca0012():
    cl, cd = xfoil.point(naca0012(), 4, 5e5)
    assert abs(cl - 0.4804) < 0.01 and abs(cd - 0.00899) < 0.0003
