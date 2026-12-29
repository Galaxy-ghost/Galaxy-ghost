# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "numpy", "scipy", "pillow"]
# ///
"""Train a flow matching model that carries a spiral galaxy to an eye or a word, and save its ODE paths.

    uv run src/flow.py eye  --out eye.npz
    uv run src/flow.py word --out word.npz --font Unbounded.ttf

The font is https://fonts.google.com/specimen/Unbounded. Both runs move the same particles, so draw.py can join the two sets of paths.
"""

import argparse
import time

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F

from shapes import disc_to_page, sample_eye, sample_galaxy, word_sampler

class Velocity(nn.Module):
    """An MLP over Fourier features plus a learned (t, y, x) grid. The grid holds the letter edges."""

    def __init__(self, hidden: int, bands: int, channels: int, grid: tuple[int, int, int]):
        super().__init__()
        self.register_buffer("freq", np.pi * 2.0 ** torch.arange(bands))
        self.register_buffer("extent", torch.tensor([1.3, 0.65]))
        self.grid = nn.Parameter(torch.randn(1, channels, *grid) * 0.01)
        self.net = nn.Sequential(
            nn.Linear(2 + 4 * bands + 1 + channels, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        where = torch.cat([x / self.extent, 2 * t - 1], -1)[None, None, None]
        local = F.grid_sample(self.grid, where, padding_mode="border", align_corners=True)[0, :, 0, 0].T
        waves = (x[..., None] * self.freq).flatten(-2)
        return self.net(torch.cat([x, waves.sin(), waves.cos(), t, local], -1))


def coupled_pairs(sample_shape, batches: int, size: int, rng: np.random.Generator):
    """Pair noise and data by optimal transport inside each batch, so the paths rarely cross."""
    x0, x1 = [], []
    for _ in range(batches):
        a, b = disc_to_page(sample_galaxy(size, rng)), sample_shape(size, rng)
        cost = ((a[:, None] - b[None]) ** 2).sum(-1)
        i, j = linear_sum_assignment(cost)
        x0.append(a[i])
        x1.append(b[j])
    return torch.tensor(np.concatenate(x0)).float(), torch.tensor(np.concatenate(x1)).float()


def train(model: Velocity, x0: torch.Tensor, x1: torch.Tensor, steps: int, batch: int, lr: float) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, total_steps=steps, pct_start=0.05)
    start = time.time()
    for step in range(steps):
        i = torch.randint(len(x0), (batch,))
        t = torch.rand(batch, 1) ** 0.6  # More steps near t = 1, where the letters get their edges.
        a, b = x0[i], x1[i]
        loss = (model((1 - t) * a + t * b, t) - (b - a)).pow(2).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 1000 == 0 or step == steps - 1:
            print(f"step {step:6d}  loss {loss.item():.5f}  {time.time() - start:5.1f}s", flush=True)


@torch.no_grad()
def integrate(model: Velocity, x0: np.ndarray, steps: int, save: int) -> np.ndarray:
    """Heun integration from t = 0 to t = 1. Returns [save + 1, n, 2]."""
    x = torch.tensor(x0).float()
    frames, dt = [x.numpy().copy()], 1 / steps
    for k in range(steps):
        t = torch.full((len(x), 1), k * dt)
        v = model(x, t)
        v_next = model(x + dt * v, t + dt)
        x = x + dt * (v + v_next) / 2
        if (k + 1) % (steps // save) == 0:
            frames.append(x.numpy().copy())
    return np.stack(frames)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("shape", choices=["eye", "word"])
    p.add_argument("--out", required=True)
    p.add_argument("--font")
    p.add_argument("--word", default="SHINAX")
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--particles", type=int, default=60000)
    p.add_argument("--seed", type=int, default=6)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    if a.shape == "word":
        sample_shape = word_sampler(a.word, a.font, weight=900, width=2.16, tracking=0.06)
    else:
        cloud = sample_eye(300_000, rng).points
        sample_shape = lambda n, rng: cloud[rng.integers(len(cloud), size=n)]
    x0, x1 = coupled_pairs(sample_shape, batches=600, size=400, rng=rng)
    model = Velocity(hidden=192, bands=4, channels=12, grid=(10, 104, 320))
    print(f"{sum(q.numel() for q in model.parameters())} parameters, {len(x0)} pairs")
    train(model, x0, x1, steps=a.steps, batch=4096, lr=4e-3)

    disc = sample_galaxy(a.particles, np.random.default_rng(a.seed))
    paths = integrate(model, disc_to_page(disc), steps=96, save=24)
    np.savez_compressed(a.out, disc=disc.astype("f4"), paths=paths.astype("f4"))


if __name__ == "__main__":
    main()
