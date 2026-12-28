"""The four networks and the helpers that load them.

Surrogate  (202 heights, alpha, Re)            -> (Cl, log Cd)      the benchmark paper's MLP
Encoder    (202 heights, condition)            -> mean, log-variance of z
Decoder    (z, condition)                      -> 22 CST coefficients -> 202 heights
Critic     (202 heights, condition)            -> realism score (WGAN-GP)

The condition is four numbers: target Cl, target log Cd, angle of attack, log Re.
"""
import numpy as np
import torch
import torch.nn as nn

from config import CST_ORDER, DATA, LATENT, MODELS
from geometry import MAX_TE_GAP, S, TE_L, TE_U

NK = S.shape[1]


def load_data():
    d = np.load(DATA / "dataset.npz")
    d = {k: d[k] for k in d.files}
    d["row_split"] = d["split"][d["row_airfoil"]]
    return d


def condition(cl, cd, alpha, re):
    """Physical targets to the four scaled condition numbers. Fixed scaling, so no data leaks in."""
    cl, cd, alpha, re = (np.asarray(v, dtype=np.float64) for v in (cl, cd, alpha, re))
    return np.stack(np.broadcast_arrays((cl - 0.7) / 0.5, (np.log(cd) - np.log(0.012)) / 0.6,
                                        (alpha - 5) / 6, np.log(re / 5e5) / 0.4), -1).astype(np.float32)


def mlp(sizes, act, norm=False, dropout=0.0):
    layers = []
    for a, b in zip(sizes[:-2], sizes[1:-1]):
        layers += [nn.Linear(a, b)] + ([nn.LayerNorm(b)] if norm else []) + [act()]
        layers += [nn.Dropout(dropout)] if dropout else []
    return nn.Sequential(*layers, nn.Linear(sizes[-2], sizes[-1]))


class Surrogate(nn.Module):
    """Returns targets on the condition scale: ((Cl-0.7)/0.5, (log Cd - log 0.012)/0.6)."""

    def __init__(self, y_mean=None, y_std=None):
        super().__init__()
        self.register_buffer("m", torch.zeros(202) if y_mean is None else torch.as_tensor(y_mean))
        self.register_buffer("s", torch.ones(202) if y_std is None else torch.as_tensor(y_std))
        self.net = mlp([204, 256, 256, 2], nn.ReLU)

    def forward(self, y, op):                       # op = condition[:, 2:4]
        return self.net(torch.cat([(y - self.m) / self.s, op], -1))


class ProjectionCritic(nn.Module):
    """Optional critic tried in step 10: score = realism of the shape + how well the shape's features match the condition (Miyato and Koyama, 2018)."""

    def __init__(self, width=256, features=128):
        super().__init__()
        act = lambda: nn.LeakyReLU(0.2)
        self.shape = nn.Sequential(mlp([202, width, width, features], act), act())
        self.match = mlp([4, 64, features], act)
        self.real = nn.Linear(features, 1)

    def forward(self, x):                           # x = 202 standardised heights, then the 4 condition numbers
        f = self.shape(x[:, :202])
        return self.real(f) + (f * self.match(x[:, 202:])).sum(1, keepdim=True) / f.shape[1] ** 0.5


class CVAEGAN(nn.Module):
    def __init__(self, y_mean=None, y_std=None, k_mean=None, k_std=None, projection=False):
        super().__init__()
        t = lambda v, n, f: f(n) if v is None else torch.as_tensor(v, dtype=torch.float32)
        self.register_buffer("ym", t(y_mean, 202, torch.zeros))
        self.register_buffer("ys", t(y_std, 202, torch.ones))
        self.register_buffer("km", t(k_mean, NK, torch.zeros))
        self.register_buffer("ks", t(k_std, NK, torch.ones))
        self.register_buffer("S", torch.tensor(S, dtype=torch.float32))
        self.enc = mlp([202 + 4, 256, 256, 2 * LATENT], lambda: nn.LeakyReLU(0.2), norm=True)
        self.dec = mlp([LATENT + 4, 256, 256, 256, NK], lambda: nn.LeakyReLU(0.2), norm=True)
        self.critic = ProjectionCritic() if projection else mlp([202 + 4, 256, 64, 1], lambda: nn.LeakyReLU(0.2), dropout=0.1)

    def encode(self, y, c):
        return self.enc(torch.cat([(y - self.ym) / self.ys, c], -1)).chunk(2, -1)

    def coefficients(self, z, c):
        k = self.dec(torch.cat([z, c], -1)) * self.ks + self.km
        mid = (k[:, TE_U] + k[:, TE_L]) / 2
        gap = (k[:, TE_U] - k[:, TE_L]).clamp(0, MAX_TE_GAP)
        k = k.clone()
        k[:, TE_U], k[:, TE_L] = mid + gap / 2, mid - gap / 2
        return k

    def decode(self, z, c):
        return self.coefficients(z, c) @ self.S.T

    def score(self, y, c):
        return self.critic(torch.cat([(y - self.ym) / self.ys, c], -1))


def load_surrogates(ids):
    out = []
    for i in ids:
        m = Surrogate(); m.load_state_dict(torch.load(MODELS / f"surrogate_{i}.pt", weights_only=True)); out.append(m.eval())
    return out


def load_generator(name="full_s0"):
    w = torch.load(MODELS / f"cvaegan_{name}.pt", weights_only=True)
    m = CVAEGAN(projection="critic.real.weight" in w); m.load_state_dict(w)
    return m.eval()


def to_physical(out):
    """Condition scale -> (Cl, Cd)."""
    out = np.asarray(out)
    return np.stack([out[..., 0] * 0.5 + 0.7, 0.012 * np.exp(out[..., 1] * 0.6)], -1)


@torch.no_grad()
def predict(surrogates, Y, alpha, re):
    """Ensemble prediction: mean (N,2) as (Cl, Cd) and spread (N,2) on the condition scale."""
    Y = torch.as_tensor(np.atleast_2d(Y), dtype=torch.float32)
    op = torch.tensor(condition(0.7, 0.012, np.broadcast_to(alpha, len(Y)), np.broadcast_to(re, len(Y))))[:, 2:]
    P = np.stack([m(Y, op).numpy() for m in surrogates])
    return to_physical(P.mean(0)), P.std(0)


@torch.no_grad()
def generate(gen, cl, cd, alpha, re, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    c = torch.tensor(condition(cl, cd, alpha, re)).expand(n, 4)
    return gen.decode(torch.randn(n, LATENT, generator=g), c).numpy()
