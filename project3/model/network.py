"""The Project 3 matching network (Person 2).

    job skills  -> SkillEncoder -+
                                 +-> InteractionBlock -+
    cand skills -> SkillEncoder -+                      +-> ScoringHead -> raw score (logit)
    numeric feature block (Person 1) -------------------+

The output is a raw compatibility score (a logit). sigmoid(score) is a compatibility score between
0 and 1; it is NOT a calibrated probability and NOT a probability of being hired.
"""
from __future__ import annotations

import torch
from torch import nn

from project3.model.config import ModelConfig
from project3.model.layers import InteractionBlock, ScoringHead, SkillEncoder


class MatchingNetwork(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        in_dim = 0
        if config.use_skill_embeddings:
            self.job_encoder = SkillEncoder(config.vocab_size, config.embedding_dim, config.pooling)
            self.cand_encoder = self.job_encoder if config.shared_encoder else SkillEncoder(
                config.vocab_size, config.embedding_dim, config.pooling)
            self.interaction = InteractionBlock()
            in_dim += InteractionBlock.out_dim(config.embedding_dim)
        if config.use_numeric:
            in_dim += config.numeric_dim
        self.head = ScoringHead(in_dim, config.hidden_sizes, config.activation, config.dropout, config.norm)

    def forward(self, job_idx: torch.Tensor, job_mask: torch.Tensor,
                cand_idx: torch.Tensor, cand_mask: torch.Tensor, numeric: torch.Tensor) -> torch.Tensor:
        """Raw scores of shape [B]. `numeric` is the preprocessed block [B, numeric_dim]."""
        parts = []
        if self.config.use_skill_embeddings:
            v = self.job_encoder(job_idx, job_mask)
            u = self.cand_encoder(cand_idx, cand_mask)
            parts.append(self.interaction(u, v))
        if self.config.use_numeric:
            parts.append(numeric)
        return self.head(torch.cat(parts, dim=-1))

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
