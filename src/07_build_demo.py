"""Step 7. Pack the trained networks into one offline web page: demo/airfoil_demo.html.

With --round 1: the networks before the second training round, in demo/airfoil_demo_round1.html."""
import argparse
import base64
import json

import numpy as np
import torch.nn as nn

from config import LATENT, ROOT, ROUNDS
from geometry import MAX_TE_GAP, S, TE_L, TE_U, X
from models import load_data, load_generator, load_surrogates

b64 = lambda t: base64.b64encode(t.detach().numpy().astype("<f2").tobytes()).decode()
r6 = lambda t: [float(f"{v:.6g}") for v in np.asarray(t).ravel()]


def layers(seq):
    out = []
    for m in seq:
        if isinstance(m, (nn.Linear, nn.LayerNorm)):
            out.append(dict(t="lin" if isinstance(m, nn.Linear) else "norm", w=b64(m.weight), b=b64(m.bias)))
        else:
            out.append(dict(t="act", n=getattr(m, "negative_slope", 0.0)))
    return out


p = argparse.ArgumentParser(); p.add_argument("--round", type=int, choices=ROUNDS, default=2); round_ = p.parse_args().round
name, judges = ROUNDS[round_]
g, d = load_generator(name), load_data()
c = d["row_cond"][d["row_split"] == "train"]
lib = {f"{int(re)}_{al}": np.round(c[(c[:, 2] == al) & (c[:, 3] == re), :2] * [1000, 1e5]).astype(int).ravel().tolist()
       for re in (3e5, 5e5, 8e5) for al in range(11)}
w = dict(latent=LATENT, x=r6(X), S=[r6(r) for r in S], km=r6(g.km), ks=r6(g.ks), te=[TE_U, TE_L], gap=MAX_TE_GAP,
         dec=layers(g.dec), lib=lib,
         sur=[dict(m=r6(s.m), s=r6(s.s), net=layers(s.net)) for s in load_surrogates(judges)])
html = (ROOT / "demo/template.html").read_text(encoding="utf-8").replace("/*WEIGHTS*/null", json.dumps(w, separators=(",", ":")))
html = html.replace("/*HITS*/", {1: "84", 2: "93"}[round_])
page = f"demo/airfoil_demo{'_round1' if round_ == 1 else ''}.html"
(ROOT / page).write_text(html, encoding="utf-8")
print(f"{page}, {len(html) / 1e6:.1f} MB")
