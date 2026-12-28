"""Step 4c (needs aerosandbox and BENCHMARK_DIR). Apply the EARLIER project's own geometry filter
(repanel, unit chord, validate) to 3,000 new shapes, for a like-for-like pass rate against its
1,072 of 3,000. Writes results/old_filter.json."""
import importlib.util
import json
import sys

import numpy as np
import torch

import geometry
from config import BENCHMARK_DIR, LATENT, RESULTS
from models import condition, load_data, load_generator

spec = importlib.util.spec_from_file_location("dl_geometry", BENCHMARK_DIR / "code/geometry.py")
dl = importlib.util.module_from_spec(spec); spec.loader.exec_module(dl)
d = load_data(); c = d["row_cond"][d["row_split"] == "train"]
pick = np.random.default_rng(0).choice(len(c), 3000)
with torch.no_grad():
    Y = load_generator().decode(torch.randn(3000, LATENT, generator=torch.Generator().manual_seed(0)),
                                torch.tensor(condition(*c[pick].T))).numpy()
n = 0
for y in Y:
    k = dl.repanel(geometry.outline(y), "a")
    k[:, 0] = (k[:, 0] - k[:, 0].min()) / np.ptp(k[:, 0])
    n += dl.validate(k)[0]
r = {"new_model": n / 3000, "earlier_vaegan": 1072 / 3000}
(RESULTS / "old_filter.json").write_text(json.dumps(r)); print(r)
