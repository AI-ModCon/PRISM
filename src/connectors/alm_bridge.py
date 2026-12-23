"""ALM Edit producer-consumer conditioning bridge (Q-Former).

Ported from upstream ``learningmatter-mit/alm`` (``src/alm/bridge.py``) so
PRISM's ``MatterGenBackend`` does not depend on an external ALM checkout on
``PYTHONPATH``, while keeping state-dict key names compatible with upstream.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class _ProducerBlock(nn.Module):
    """One Q-Former block: cross-attend source, self-attend queries, then MLP."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        mlp_ratio: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.ln_cross_q = nn.LayerNorm(dim)
        self.ln_cross_kv = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(
            dim, n_heads, dropout=dropout, batch_first=True
        )

        self.ln_self = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(
            dim, n_heads, dropout=dropout, batch_first=True
        )

        self.ln_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mlp_ratio, dim),
            nn.Dropout(dropout),
        )

    def forward(self, queries: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        q = self.ln_cross_q(queries)
        kv = self.ln_cross_kv(source)
        attn_out, _ = self.cross_attn(q, kv, kv, need_weights=False)
        queries = queries + attn_out

        s = self.ln_self(queries)
        self_out, _ = self.self_attn(s, s, s, need_weights=False)
        queries = queries + self_out

        queries = queries + self.mlp(self.ln_mlp(queries))
        return queries


class AtomsMapperProducerConsumer(nn.Module):
    """Map LLM readout states ``(B, S, hidden_dim)`` to ``(B, M, out_dim)`` queries.

    The first ``n_context`` source positions receive type 0 (context) and the
    remaining ``source_len - n_context`` positions receive type 1 (atom tokens).
    ``out_proj_init_std=0.0`` matches upstream zero initialization; a positive
    value initializes ``out_proj.weight`` from ``N(0, std^2)`` for empirical
    gradient-flow studies.
    """

    type_ids: torch.Tensor

    def __init__(
        self,
        hidden_dim: int = 2048,
        out_dim: int = 512,
        num_queries: int = 16,
        depth: int = 2,
        n_heads: int = 8,
        source_len: int = 136,
        n_context: int = 128,
        mlp_ratio: int = 4,
        dropout: float = 0.0,
        pool: str = "none",
        out_norm: bool = False,
        out_proj_init_std: float = 0.0,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0 or out_dim <= 0 or source_len <= 0 or num_queries <= 0:
            raise ValueError(
                "hidden_dim, out_dim, source_len, and num_queries must be positive; "
                f"got hidden_dim={hidden_dim}, out_dim={out_dim}, "
                f"source_len={source_len}, num_queries={num_queries}"
            )
        if n_context < 0 or n_context > source_len:
            raise ValueError(
                f"n_context must be in [0, source_len]; got n_context={n_context}, "
                f"source_len={source_len}"
            )
        if out_dim % n_heads != 0:
            raise ValueError(f"out_dim={out_dim} must be divisible by n_heads={n_heads}")
        if pool not in ("none", "mean", "query0"):
            raise ValueError(f"pool must be 'none'|'mean'|'query0'; got {pool!r}")
        if (
            isinstance(out_proj_init_std, bool)
            or not isinstance(out_proj_init_std, (int, float))
            or not math.isfinite(out_proj_init_std)
            or out_proj_init_std < 0.0
        ):
            raise ValueError(
                f"out_proj_init_std must be a finite nonnegative number, got {out_proj_init_std!r}"
            )

        self.pool = pool
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.num_queries = num_queries
        self.depth = depth
        self.n_heads = n_heads
        self.source_len = source_len
        self.n_context = n_context
        self.out_proj_init_std = float(out_proj_init_std)

        self.in_proj = nn.Linear(hidden_dim, out_dim)

        self.pos_emb = nn.Parameter(torch.zeros(1, source_len, out_dim))
        nn.init.normal_(self.pos_emb, std=0.02)

        self.type_emb = nn.Embedding(2, out_dim)
        nn.init.normal_(self.type_emb.weight, std=0.02)
        type_ids = torch.zeros(source_len, dtype=torch.long)
        if n_context < source_len:
            type_ids[n_context:] = 1
        self.register_buffer("type_ids", type_ids, persistent=False)

        self.query_emb = nn.Parameter(torch.zeros(1, num_queries, out_dim))
        nn.init.normal_(self.query_emb, std=0.02)

        self.blocks = nn.ModuleList(
            [
                _ProducerBlock(out_dim, n_heads, mlp_ratio=mlp_ratio, dropout=dropout)
                for _ in range(depth)
            ]
        )

        self.final_ln = nn.LayerNorm(out_dim)
        self.out_proj = nn.Linear(out_dim, out_dim)
        if self.out_proj_init_std == 0.0:
            nn.init.zeros_(self.out_proj.weight)
        else:
            nn.init.normal_(self.out_proj.weight, std=self.out_proj_init_std)
        nn.init.zeros_(self.out_proj.bias)
        self.out_norm = nn.LayerNorm(out_dim) if out_norm else None

        self.dir_head = nn.Linear(out_dim, 2)
        self.dir_proto = nn.Parameter(torch.randn(out_dim) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            expected = self.source_len * self.hidden_dim
            if x.size(1) != expected:
                raise ValueError(
                    f"flat QFormer input has dim={x.size(1)}, expected "
                    f"source_len*hidden_dim={self.source_len}*{self.hidden_dim}={expected}"
                )
            x = x.view(x.size(0), self.source_len, self.hidden_dim)
        elif x.dim() == 3:
            if x.size(1) != self.source_len or x.size(2) != self.hidden_dim:
                raise ValueError(
                    f"sequence QFormer input has shape={tuple(x.shape)}, expected "
                    f"(B, {self.source_len}, {self.hidden_dim})"
                )
        else:
            raise ValueError(
                f"QFormer input must be flat (B, S*H) or sequence (B, S, H); got {tuple(x.shape)}"
            )

        batch_size = x.size(0)
        src = self.in_proj(x) + self.pos_emb + self.type_emb(self.type_ids).unsqueeze(0)
        queries = self.query_emb.expand(batch_size, -1, -1)

        for block in self.blocks:
            queries = block(queries, src)

        out = self.out_proj(self.final_ln(queries))
        if self.out_norm is not None:
            out = self.out_norm(out)
        if self.pool == "mean":
            out = out.mean(dim=1)
        elif self.pool == "query0":
            out = out[:, 0, :]
        return out
