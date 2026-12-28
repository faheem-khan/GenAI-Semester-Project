"""Step 3. Train the conditional VAE-GAN.

python 03_train_generator.py                             full model
python 03_train_generator.py --name noconsist --cons 0   without the target-consistency loss
python 03_train_generator.py --name noadv --adv 0        without the adversarial loss

Loss = reconstruction + beta*KL + adv*(-critic score) + cons*(target miss predicted by the
guide surrogates).  The last two are also applied to shapes decoded from random z, which
is how the model is used after training.
"""
import argparse
import csv
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from config import DATA, LATENT, MODELS, N_GUIDE, RESULTS
from models import CVAEGAN, condition, load_data, load_surrogates

_choice = RESULTS / "tuning/choice.json"          # written by 02b_tune.py
BEST = json.loads(_choice.read_text()) if _choice.exists() else dict(beta=0.05, cons=1.0)
a = argparse.ArgumentParser()
a.add_argument("--name", default="full"); a.add_argument("--seed", type=int, default=0)
a.add_argument("--progress", action="store_true", help="print how far it is, for quick_check.py")
a.add_argument("--steps", type=int, default=9000); a.add_argument("--batch", type=int, default=128)
a.add_argument("--beta", type=float, default=BEST["beta"]); a.add_argument("--adv", type=float, default=0.02)
a.add_argument("--cons", type=float, default=BEST["cons"]); a.add_argument("--threads", type=int, default=1)
a.add_argument("--guides", nargs="+", default=list(range(N_GUIDE)))                                  # round 2: v2_0 v2_1
a.add_argument("--extra", nargs="*", default=[], help="generated shapes with their XFOIL values")      # round 2
a.add_argument("--projection", action="store_true"); a.add_argument("--n-critic", type=int, default=1)  # round 2
a = a.parse_args()
torch.manual_seed(a.seed); torch.set_num_threads(a.threads)
rng = np.random.default_rng(a.seed)

d = load_data()
Y, C = torch.tensor(d["Y"]), torch.tensor(condition(*d["row_cond"].T))
train_airfoils = np.flatnonzero(d["split"] == "train")
order = np.argsort(d["row_airfoil"], kind="stable")
start = np.searchsorted(d["row_airfoil"][order], np.arange(len(Y) + 1))
Ytr, Ktr = Y[train_airfoils], torch.tensor(d["K"][train_airfoils])
net = CVAEGAN(Ytr.mean(0), Ytr.std(0) + 2e-3, Ktr.mean(0), Ktr.std(0), projection=a.projection)
guides = load_surrogates(a.guides) if a.cons else []
for g in guides:
    g.requires_grad_(False)

gen_params = [*net.enc.parameters(), *net.dec.parameters()]
og = torch.optim.Adam(gen_params, 1e-3, betas=(0.5, 0.95))
oc = torch.optim.Adam(net.critic.parameters(), 3e-4, betas=(0.5, 0.95))
sg = torch.optim.lr_scheduler.CosineAnnealingLR(og, a.steps, 2e-5)


def batch():
    """Airfoils uniformly at random, then one of that airfoil's operating points."""
    i = rng.choice(train_airfoils, a.batch)
    r = order[start[i] + (rng.random(a.batch) * (start[i + 1] - start[i])).astype(int)]
    return Y[i], C[r]


extra = [np.load(DATA / n) for n in a.extra]
if extra:                                         # a generated shape is a correct example for the values it really reached
    Yx, Cx = torch.tensor(np.concatenate([e["Y"] for e in extra])), torch.tensor(condition(*np.concatenate([e["cond"] for e in extra]).T))
    n_real = a.batch * 3 // 4


def add_extra(y, c):
    """Replace the last quarter of the batch by generated shapes. The critic still sees only real ones as real."""
    j = torch.tensor(rng.integers(0, len(Yx), a.batch - n_real))
    return torch.cat([y[:n_real], Yx[j]]), torch.cat([c[:n_real], Cx[j]])


def penalty(y, f, c):
    e = torch.rand(len(y), 1)
    m = (e * y + (1 - e) * f).requires_grad_(True)
    # gradient measured per standardised height, the units the critic sees
    g, = torch.autograd.grad(net.score(m, c).sum(), m, create_graph=True)
    return (((g * net.ys).norm(2, 1) - 1) ** 2).mean()


def miss(y, c):
    return torch.stack([F.smooth_l1_loss(g(y, c[:, 2:]), c[:, :2]) for g in guides]).mean()


log, t0 = [], time.time()
for step in range(1, a.steps + 1):
    if a.progress and step % 20 == 0:
        print("PROGRESS", step, a.steps, flush=True)
    ramp = min(1.0, step / (0.3 * a.steps))
    y, c = batch()
    if extra:
        y, c = add_extra(y, c)
    mu, lv = net.encode(y, c)
    lv = lv.clamp(-8, 4)
    rec = net.decode(mu + torch.randn_like(mu) * (0.5 * lv).exp(), c)
    new = net.decode(torch.randn(len(y), LATENT), c)
    l_rec = (((rec - y) / net.ys) ** 2).mean()
    l_kl = 0.5 * (mu**2 + lv.exp() - 1 - lv).sum(1).mean()
    loss = l_rec + a.beta * ramp * l_kl
    l_adv = l_con = l_cri = torch.zeros(())
    if a.adv:
        for k in range(a.n_critic):
            if k:
                yr, cr = batch()
                with torch.no_grad():
                    fake = net.decode(torch.randn(len(yr), LATENT), cr)
            else:
                m = n_real if extra else len(y)
                yr, cr, fake = y[:m], c[:m], new.detach()[:m]
            l_cri = net.score(fake, cr).mean() - net.score(yr, cr).mean() + 10 * penalty(yr, fake, cr)
            oc.zero_grad(); l_cri.backward(); oc.step()
        l_adv = -net.score(new, c).mean()
        loss = loss + a.adv * ramp * l_adv
    if a.cons:
        l_con = (miss(rec, c) + miss(new, c)) / 2
        loss = loss + a.cons * ramp * l_con
    og.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(gen_params, 1.0)
    og.step(); sg.step()
    if step % 100 == 0:
        log.append([step, *(round(v.item(), 5) for v in (l_rec, l_kl, l_adv, l_cri, l_con))])
tag = f"{a.name}_s{a.seed}"
torch.save(net.state_dict(), MODELS / f"cvaegan_{tag}.pt")
with open(RESULTS / f"cvaegan_{tag}_history.csv", "w", newline="") as f:
    csv.writer(f).writerows([("step", "recon", "kl", "adv", "critic", "consistency"), *log])
print(tag, "last", log[-1], f"{time.time() - t0:.0f}s")
