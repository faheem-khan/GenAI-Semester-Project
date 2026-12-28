"""Step 2. Train one MLP surrogate:  python 02_train_surrogate.py --id 0
Run for ids 0..4 (0-1 guide the generator, 2-4 only rank its output).
Round 2:  python 02_train_surrogate.py --id 0 --extra generated_labels.npz   also learns from generated shapes, saved as surrogate_v2_0.pt"""
import argparse
import copy
import csv

import numpy as np
import torch

from config import DATA, MODELS, RESULTS
from models import Surrogate, condition, load_data

a = argparse.ArgumentParser(); a.add_argument("--id", type=int, default=0)
a.add_argument("--epochs", type=int, default=60)
a.add_argument("--extra", nargs="*", default=[]); a.add_argument("--tag", default="v2_")
a.add_argument("--progress", action="store_true", help="print how far it is, for quick_check.py"); a = a.parse_args()
torch.manual_seed(100 + a.id); torch.set_num_threads(1)

d = load_data()
Y = torch.tensor(d["Y"]); idx = torch.tensor(d["row_airfoil"])
C = torch.tensor(condition(*d["row_cond"].T))
tr, va = (torch.tensor(np.flatnonzero(d["row_split"] == s)) for s in ("train", "val"))
Ytr = Y[torch.tensor(d["split"] == "train")]
vg = None
for name in a.extra:                               # 1 target in 10 is kept aside to measure the error on generated shapes
    e = np.load(DATA / name); aside = e["group"] % 10 == 0; n0, r0 = len(Y), len(C)
    Y = torch.cat([Y, torch.tensor(e["Y"])]); C = torch.cat([C, torch.tensor(condition(*e["cond"].T))])
    idx = torch.cat([idx, torch.arange(n0, len(Y))])
    tr = torch.cat([tr, *[r0 + torch.tensor(np.flatnonzero(~aside))] * 3])      # three times each, or 80,000 real rows drown them
    vg = torch.cat([*([vg] if vg is not None else []), r0 + torch.tensor(np.flatnonzero(aside))])
net = Surrogate(Ytr.mean(0), Ytr.std(0) + 1e-4)
opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
steps = a.epochs * (len(tr) // 256 + 1)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
w = torch.tensor([1.0, 2.0])                       # the paper weights drag twice as much as lift
best, state, hist = 1e9, None, []
for ep in range(a.epochs):
    net.train(); tot = 0.0
    for k, b in enumerate(tr[torch.randperm(len(tr))].split(256)):
        if a.progress and k % 50 == 0:
            print("PROGRESS", ep * (len(tr) // 256 + 1) + k, steps, flush=True)
        loss = (((net(Y[idx[b]], C[b, 2:]) - C[b, :2]) ** 2) * w).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(b)
    net.eval()
    with torch.no_grad():
        error = lambda q: (((net(Y[idx[q]], C[q, 2:]) - C[q, :2]) ** 2) * w).mean().item()
        v = error(va) if vg is None else (error(va) + error(vg)) / 2
    hist.append((ep + 1, tot / len(tr), v))
    if v < best:
        best, state = v, copy.deepcopy(net.state_dict())
tag = f"{a.tag if a.extra else ''}{a.id}"
torch.save(state, MODELS / f"surrogate_{tag}.pt")
with open(RESULTS / f"surrogate_{tag}_history.csv", "w", newline="") as f:
    csv.writer(f).writerows([("epoch", "train_loss", "val_loss"), *hist])
print(f"surrogate {tag}: best validation loss {best:.4f}")
