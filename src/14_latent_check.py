"""Step 14 (optional). How many of the 16 z numbers does the final generator really use? Prints a short answer, about 10 seconds."""
import numpy as np
import torch

from config import LATENT, ROUNDS
from models import condition, load_data, load_generator

d, net = load_data(), load_generator(ROUNDS[2][0])
rows = np.random.default_rng(0).choice(np.flatnonzero(d["row_split"] == "test"), 4000, replace=False)
y, c = torch.tensor(d["Y"][d["row_airfoil"][rows]]), torch.tensor(condition(*d["row_cond"][rows].T))
rms = lambda a, b: ((a - b) ** 2).mean(1).sqrt().mean().item()
with torch.no_grad():
    mu, lv = net.encode(y, c); lv = lv.clamp(-8, 4)
    kl = (0.5 * (mu**2 + lv.exp() - 1 - lv)).mean(0)
    zero = net.decode(torch.zeros_like(mu), c)
    effect = [rms(net.decode(torch.eye(LATENT)[k].expand(len(c), -1), c), zero) for k in range(LATENT)]
    main = int(np.argmax(effect))
    z = torch.randn(1000, LATENT, generator=torch.Generator().manual_seed(0))
    shapes = net.decode(z, torch.tensor(condition(1.2, 0.012, 6, 5e5)).expand(1000, -1)).numpy()
    thickness = (shapes[:, :101] - shapes[:, 101:]).max(1)
print("information per z number (KL), largest first:", np.round(np.sort(kl.numpy())[::-1][:6], 2))
print("shape change when one z number goes from 0 to 1, largest first:", np.round(np.sort(effect)[::-1][:6], 4))
print(f"z number {main} does most of the work; its correlation with thickness is {np.corrcoef(z[:, main], thickness)[0, 1]:.2f}")
