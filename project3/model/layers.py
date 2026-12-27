"""Reusable building blocks: skill encoder, interaction block and scoring head (Person 2)."""
from __future__ import annotations

import torch
from torch import nn

from project3.model.config import PAD_INDEX, SKILL_OFFSET
from project3.model.masking import masked_max, masked_mean


def make_activation(name: str) -> nn.Module:
    return {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}[name]()


class SkillEncoder(nn.Module):
    """Embeds a padded skill sequence and pools it into one vector per row.

    Padding positions are masked out of the pooling, so what is stored in the PAD embedding row (or
    how long the padding is) can never change the output.
    """

    def __init__(self, vocab_size: int, embedding_dim: int, pooling: str = "mean"):
        super().__init__()
        self.pooling = pooling
        self.embedding = nn.Embedding(vocab_size + SKILL_OFFSET, embedding_dim, padding_idx=PAD_INDEX)

    def forward(self, idx: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(idx)
        return masked_max(emb, mask) if self.pooling == "max" else masked_mean(emb, mask)


class InteractionBlock(nn.Module):
    """Combine the candidate vector u and the job vector v: [u, v, u*v, |u-v|]."""

    @staticmethod
    def out_dim(embedding_dim: int) -> int:
        return 4 * embedding_dim

    def forward(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return torch.cat([u, v, u * v, (u - v).abs()], dim=-1)


class ScoringHead(nn.Module):
    """Small MLP that turns the combined features into one raw score (a logit)."""

    def __init__(self, in_dim: int, hidden_sizes, activation: str = "relu", dropout: float = 0.2, norm: str = "none"):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for size in hidden_sizes:
            layers.append(nn.Linear(prev, size))
            if norm == "layer":
                layers.append(nn.LayerNorm(size))
            elif norm == "batch":
                layers.append(nn.BatchNorm1d(size))
            layers.append(make_activation(activation))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = size
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)
