"""Diffusion transformer that generates the next 64 reference frames from measured states and a box goal.

The network follows DiPLO (arXiv 2610.24847): conditions are extra tokens in one sequence, the noise level enters
through AdaLN-Zero, the network predicts v, and 10 noise levels are used for training and sampling. Unlike DiPLO it
never sees a reference motion, and rotations are diffused as plain 6D vectors.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from planner_dataset import GOAL_DIM, STATE_DIM


class Block(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm1, self.norm2 = nn.RMSNorm(width, elementwise_affine=False), nn.RMSNorm(width, elementwise_affine=False)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.q_norm, self.k_norm = nn.RMSNorm(width // heads), nn.RMSNorm(width // heads)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * width, width))
        self.drop = nn.Dropout(dropout)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        nn.init.zeros_(self.modulation[1].weight)
        nn.init.zeros_(self.modulation[1].bias)

    def forward(self, x, condition):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.modulation(condition)[:, None].chunk(6, dim=-1)
        h = self.norm1(x) * (1 + scale1) + shift1
        q, k, v = self.qkv(h).unflatten(-1, (3, self.heads, -1)).permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(self.q_norm(q), self.k_norm(k), v, dropout_p=self.dropout if self.training else 0.0)
        x = x + gate1 * self.drop(self.out(h.transpose(1, 2).flatten(-2)))
        return x + gate2 * self.drop(self.mlp(self.norm2(x) * (1 + scale2) + shift2))


class MotionPlanner(nn.Module):
    """All inputs and outputs are normalized; see planner_dataset.PlannerWindows."""

    def __init__(self, history=3, horizon=64, width=256, layers=4, heads=4, dropout=0.1, levels=10):
        super().__init__()
        self.config = dict(history=history, horizon=horizon, width=width, layers=layers, heads=heads, dropout=dropout, levels=levels)
        self.horizon, self.width, self.levels = horizon, width, levels

        def embed(size):
            return nn.Sequential(nn.Linear(size, width), nn.SiLU(), nn.Linear(width, width))

        self.embed_history, self.embed_goal, self.embed_target = embed(STATE_DIM), embed(GOAL_DIM), embed(STATE_DIM)
        self.embed_level = embed(width)
        self.position = nn.Parameter(0.02 * torch.randn(1, history + 1 + horizon, width))
        self.blocks = nn.ModuleList(Block(width, heads, dropout) for _ in range(layers))
        self.norm = nn.RMSNorm(width, elementwise_affine=False)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        self.head = nn.Linear(width, STATE_DIM)
        for layer in (self.modulation[1], self.head):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

        # Cosine schedule; index k = 0 is clean data and k = levels is (almost) pure noise.
        steps = torch.arange(levels + 1, dtype=torch.float64) / levels
        curve = torch.cos((steps + 0.008) / 1.008 * math.pi / 2) ** 2
        beta = (1 - curve[1:] / curve[:-1]).clamp(max=0.999)
        alpha_bar = torch.cat([torch.ones(1, dtype=torch.float64), torch.cumprod(1 - beta, 0)])
        self.register_buffer("alpha_bar", alpha_bar.float(), persistent=False)

    def forward(self, noisy, level, history, goal):
        half = self.width // 2
        frequency = torch.exp(-math.log(10000) * torch.arange(half, device=noisy.device) / half)
        angle = 100.0 * level[:, None] / self.levels * frequency
        condition = self.embed_level(torch.cat([angle.sin(), angle.cos()], dim=-1))
        tokens = torch.cat([self.embed_history(history), self.embed_goal(goal)[:, None], self.embed_target(noisy)], dim=1)
        x = tokens + self.position
        for block in self.blocks:
            x = block(x, condition)
        shift, scale = self.modulation(condition)[:, None].chunk(2, dim=-1)
        return self.head(self.norm(x[:, -self.horizon:]) * (1 + scale) + shift)

    def corrupt(self, target, level, noise):
        """Noisy chunk at the given level and the v the network has to predict for it."""
        signal = self.alpha_bar[level].sqrt()[:, None, None]
        spread = (1 - self.alpha_bar[level]).sqrt()[:, None, None]
        return signal * target + spread * noise, signal * noise - spread * target

    def denoise_step(self, x, k, v):
        """Mean of the DDPM reverse step from level k to k - 1."""
        now, before = self.alpha_bar[k], self.alpha_bar[k - 1]
        clean = now.sqrt() * x - (1 - now).sqrt() * v
        alpha = now / before
        return (before.sqrt() * (1 - alpha) * clean + alpha.sqrt() * (1 - before) * x) / (1 - now)

    @torch.no_grad()
    def generate(self, history, goal, noise=None):
        """Plan one chunk per batch entry. Only the initial noise is random, as in DiPLO's deployment."""
        x = torch.randn(len(history), self.horizon, STATE_DIM, device=history.device) if noise is None else noise
        for k in range(self.levels, 0, -1):
            level = torch.full((len(x),), k, device=x.device)
            x = self.denoise_step(x, k, self(x, level, history, goal).float())
        return x
