"""Airfoil shape representation and geometric validity rules.

A shape is 202 numbers: the upper then the lower surface height y at the same
101 x-positions (cosine spacing, dense at the nose and tail).  The generator
does not output these directly; it outputs 22 CST (Kulfan) coefficients, and a
fixed matrix turns those into the 202 heights.  That makes every generated
surface smooth and closes the nose by construction.
"""
import numpy as np
from scipy.special import comb

from config import CST_ORDER, NS

X = 0.5 * (1 - np.cos(np.linspace(0, np.pi, NS)))


def cst_matrix(n=CST_ORDER):
    """(202, 2*(n+3)) matrix S with y = S @ k. Per surface: n+1 Bernstein weights,
    one leading-edge term, one trailing-edge height."""
    shape = np.sqrt(X) * (1 - X)
    side = np.stack([comb(n, i) * X**i * (1 - X) ** (n - i) * shape for i in range(n + 1)]
                    + [X * (1 - X) ** (n + 0.5), X], axis=1)
    zero = np.zeros_like(side)
    return np.block([[side, zero], [zero, side]])


S = cst_matrix()


TE_U, TE_L = CST_ORDER + 2, 2 * CST_ORDER + 5      # columns holding the two tail heights
MAX_TE_GAP = 0.0045


def close_tail(K):
    """Keep the tail gap (upper minus lower) between 0 and MAX_TE_GAP; the mid-height is unchanged."""
    K = np.array(K, copy=True)
    mid, gap = (K[:, TE_U] + K[:, TE_L]) / 2, np.clip(K[:, TE_U] - K[:, TE_L], 0, MAX_TE_GAP)
    K[:, TE_U], K[:, TE_L] = mid + gap / 2, mid - gap / 2
    return K


def fit_cst(Y, ridge=1e-7):
    """CST coefficients of shapes Y (N, 202). Tail heights are read off the shape, the rest
    is least squares; a tiny ridge keeps the coefficients bounded."""
    Y = np.atleast_2d(Y).astype(np.float64)
    K = np.zeros((len(Y), S.shape[1]))
    K[:, TE_U], K[:, TE_L] = Y[:, NS - 1], Y[:, -1]
    K = close_tail(K)
    free = np.setdiff1d(np.arange(S.shape[1]), [TE_U, TE_L])
    A = S[:, free]
    K[:, free] = np.linalg.solve(A.T @ A + ridge * np.eye(len(free)), A.T @ (Y - K @ S.T).T).T
    return K


def read_dat(path):
    rows = [l.split() for l in open(path).read().splitlines()[1:]]
    return np.array([[float(v) for v in r] for r in rows if len(r) == 2])


def write_dat(path, y, name="airfoil"):
    with open(path, "w") as f:
        f.write(name + "\n")
        for px, py in outline(y):
            f.write(f"{px:.6f} {py:.6f}\n")


def level(Y):
    """Shapes turned so that the middle of the tail is at height 0, for comparing copies stored at another angle."""
    Y = np.atleast_2d(Y)
    return Y - (Y[:, [NS - 1]] + Y[:, [-1]]) / 2 * np.r_[X, X]


def split_surfaces(c):
    """201-point outline (tail -> upper -> nose -> lower -> tail) to 202 heights."""
    le = int(np.argmin(c[:, 0]))
    x0, x1 = c[:, 0].min(), c[:, 0].max()
    up, lo = c[: le + 1][::-1], c[le:]
    return np.concatenate([np.interp(X, (s[:, 0] - x0) / (x1 - x0), s[:, 1]) for s in (up, lo)])


def outline(y):
    """202 heights to the 201-point closed outline XFOIL reads."""
    yu, yl = y[:NS], y[NS:]
    return np.concatenate([np.stack([X[::-1], yu[::-1]], 1), np.stack([X[1:], yl[1:]], 1)])


RULES = ("no_self_intersection", "thickness_6_to_30pct", "closed_nose_and_tail", "smooth", "panel_angle")


def check(Y):
    """Apply every rule to shapes Y (N, 202). Returns {rule: bool array}."""
    Y = np.atleast_2d(Y)
    yu, yl = Y[:, :NS], Y[:, NS:]
    t = yu - yl
    inner = (X > 0.001) & (X < 0.995)
    tmax = t.max(1)
    gap_te, gap_le = t[:, -1], np.abs(t[:, 0])
    # smoothness: count curvature sign changes (wiggles) away from nose and tail
    wiggles = np.zeros(len(Y), int)
    for s in (yu, yl):
        slope = np.diff(s, axis=1) / np.diff(X)
        xm = 0.5 * (X[1:] + X[:-1])
        curv = np.diff(slope, axis=1) / np.diff(xm)
        curv = curv[:, (X[1:-1] > 0.05) & (X[1:-1] < 0.95)]
        for i, k in enumerate(curv):
            k = k[np.abs(k) > 0.05]
            wiggles[i] += int((np.diff(np.sign(k)) != 0).sum())
    turn = np.array([_max_turn(y) for y in Y])
    return {
        "no_self_intersection": (t[:, inner] > 0).all(1),
        "thickness_6_to_30pct": (tmax >= 0.06) & (tmax <= 0.30),
        "closed_nose_and_tail": (gap_te >= -1e-6) & (gap_te < 0.005) & (gap_le < 1e-6),
        "smooth": wiggles <= 4,
        "panel_angle": turn <= 65.0,
    }


def _max_turn(y):
    c = outline(y)
    a = np.unwrap(np.arctan2(np.diff(c[:, 1]), np.diff(c[:, 0])))
    return np.degrees(np.abs(np.diff(a)).max())


def is_valid(Y):
    return np.logical_and.reduce(list(check(Y).values()))


def rms_distance(A, B):
    """Pairwise RMS height difference in chords, (len(A), len(B))."""
    A, B = np.atleast_2d(A).astype(np.float64), np.atleast_2d(B).astype(np.float64)
    d2 = (A**2).mean(1)[:, None] + (B**2).mean(1)[None] - 2 * A @ B.T / A.shape[1]
    return np.sqrt(np.maximum(d2, 0))
