"""Gene Ontology graph encoder (BioReason-Pro's unified GO encoder, ported).

All GO terms form one graph. Each term starts from a frozen text embedding (Qwen3-Embedding-4B,
2560-d, precomputed), three GAT layers pass messages along the ontology edges, and a cross-attention
reducer with ``num_tokens`` learned queries compresses the term set to a fixed ``(num_tokens, 2560)``
block. The result does **not** depend on the protein: every example in a batch receives the same GO-context
tokens (a learned prefix), exactly as in BioReason-Pro. The encoder is trainable.

Inputs: the model's generic modality path passes ``inputs["go_graph"]``, a placeholder tensor whose first
dimension is the batch size (the dataset emits ``torch.zeros(1)`` per example); only that size is used.

Assets (not in the repo's shipped weights):
  * ``go_obo``: ``go-basic.obo`` (in BioReason-Pro/bioreason2/dataset/).
  * ``go_embeddings``: either a directory of ``GO_xxxxxxx.safetensors`` files or the single packed
    ``go_embeddings.pt`` produced by ``applications/bioreason/helpers/pack_go_embeddings.py`` (preferred:
    one read instead of ~43k small files per rank). The embeddings are a non-persistent buffer, so they
    are not stored in checkpoints.

obonet is not required: a small OBO parser is included. Edges are every ``is_a`` and ``relationship``
link between non-obsolete terms of the three namespaces, directed child to parent.
"""

from __future__ import annotations

import logging
import os
import re

import torch
import torch.nn as nn

from .base import ModalityEncoder

logger = logging.getLogger(__name__)

NAMESPACES = ("biological_process", "molecular_function", "cellular_component")
_GO_ID = re.compile(r"GO:\d{7}")


def parse_obo(path: str) -> tuple[list[str], list[tuple[str, str]]]:
    """Return (term ids, child->parent edges) for non-obsolete terms of the three GO namespaces."""
    terms: dict[str, str] = {}
    edges: list[tuple[str, str]] = []
    cur: dict | None = None

    def flush():
        if cur and cur.get("id") and not cur.get("obsolete") and cur.get("namespace") in NAMESPACES:
            terms[cur["id"]] = cur["namespace"]
            edges.extend((cur["id"], parent) for parent in cur["parents"])

    with open(path) as f:
        for raw in f:
            line = raw.strip()
            if line.startswith("["):
                flush()
                cur = {"parents": []} if line == "[Term]" else None
                continue
            if cur is None or ":" not in line:
                continue
            key, _, value = line.partition(":")
            value = value.strip()
            if key == "id":
                cur["id"] = value
            elif key == "namespace":
                cur["namespace"] = value
            elif key == "is_obsolete":
                cur["obsolete"] = value == "true"
            elif key == "is_a":
                m = _GO_ID.search(value)
                if m:
                    cur["parents"].append(m.group())
            elif key == "relationship":
                m = _GO_ID.search(value)
                if m:
                    cur["parents"].append(m.group())
    flush()
    ids = sorted(terms)
    keep = set(ids)
    return ids, [(c, p) for c, p in edges if c in keep and p in keep]


def load_go_embeddings(path: str, term_ids: list[str]) -> torch.Tensor:
    """(len(term_ids), 2560) bf16 matrix in ``term_ids`` order, from a packed .pt or a safetensors directory."""
    if os.path.isfile(path):
        pack = torch.load(path, map_location="cpu")
        index = {t: i for i, t in enumerate(pack["terms"])}
        missing = [t for t in term_ids if t not in index]
        if missing:
            raise ValueError(f"{len(missing)} GO terms have no embedding, e.g. {missing[:3]}")
        return pack["embeddings"][[index[t] for t in term_ids]].to(torch.bfloat16)
    from safetensors import safe_open

    rows = []
    for t in term_ids:
        fp = os.path.join(path, t.replace(":", "_") + ".safetensors")
        if not os.path.exists(fp):
            raise ValueError(f"missing GO embedding file {fp}")
        with safe_open(fp, framework="pt") as f:
            rows.append(f.get_tensor(next(iter(f.keys()))).to(torch.bfloat16))
    return torch.stack(rows)


_BIOREASON_PRO_KEY_MAP = (
    ("gat_layers.", "gat."),
    ("output_projection.", "out."),
    ("cross_attention_reducer.cross_attention.", "reducer.attn."),
    ("cross_attention_reducer.layer_norm1.", "reducer.norm1."),
    ("cross_attention_reducer.layer_norm2.", "reducer.norm2."),
    ("cross_attention_reducer.", "reducer."),  # query_embeddings, ffn.*
)


def rename_bioreason_pro_keys(state: dict) -> dict:
    """Map a BioReason-Pro ``go_encoder.pt`` state dict onto :class:`GOGraphEncoder` parameter names."""
    out = {}
    for key, value in state.items():
        for old, new in _BIOREASON_PRO_KEY_MAP:
            if key.startswith(old):
                key = new + key[len(old):]
                break
        out[key] = value
    return out


class CrossAttentionReducer(nn.Module):
    """``num_queries`` learned queries attend over the GO term features; residual + LayerNorm + FFN."""

    def __init__(self, dim: int = 2560, num_queries: int = 200, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.query_embeddings = nn.Parameter(torch.empty(num_queries, dim))
        nn.init.xavier_uniform_(self.query_embeddings)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 4, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, N, dim) term features -> (B, num_queries, dim)."""
        q = self.query_embeddings.unsqueeze(0).expand(x.size(0), -1, -1)
        a, _ = self.attn(q, x, x)
        h = self.norm1(q + a)
        return self.norm2(h + self.ffn(h))


class GOGraphEncoder(ModalityEncoder):
    """Trainable GO ontology encoder producing a fixed, protein-independent block of GO-context tokens."""

    # No pretrained source: its weights must be in every checkpoint, even when frozen.
    always_save_weights = True

    def __init__(
        self,
        go_obo: str,
        go_embeddings: str,
        num_tokens: int = 200,
        hidden_dim: int = 512,
        num_gat_layers: int = 3,
        num_heads: int = 8,
        embedding_dim: int = 2560,
        dropout: float = 0.1,
    ):
        super().__init__(embedding_dim)
        try:
            from torch_geometric.nn import GATConv
        except ImportError as e:  # pragma: no cover
            raise ImportError("GOGraphEncoder needs torch_geometric (GATConv)") from e
        self.num_tokens = num_tokens
        ids, edges = parse_obo(go_obo)
        index = {t: i for i, t in enumerate(ids)}
        self.term_ids = ids
        ei = torch.tensor([[index[c], index[p]] for c, p in edges], dtype=torch.long).t().contiguous()
        self.register_buffer("edge_index", ei, persistent=False)
        self.register_buffer("term_embeddings", load_go_embeddings(go_embeddings, ids), persistent=False)
        logger.info(f"GO graph: {len(ids)} terms, {ei.shape[1]} edges")

        per_head = hidden_dim // num_heads
        self.gat = nn.ModuleList(
            [GATConv(embedding_dim, per_head, heads=num_heads, dropout=dropout)]
            + [GATConv(hidden_dim, per_head, heads=num_heads, dropout=dropout) for _ in range(num_gat_layers - 1)]
        )
        self.drop = nn.Dropout(dropout)
        self.act = nn.GELU()
        self.out = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, embedding_dim))
        self.reducer = CrossAttentionReducer(embedding_dim, num_tokens, num_heads, dropout)
        for m in [*self.out, self.reducer.ffn]:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def load_bioreason_pro_weights(self, path: str) -> None:
        """Load BioReason-Pro's trained GO encoder (``go_encoder.pt``, shipped with its released models).

        Strict: every tensor of this encoder must be present with a matching shape, so a wrong file or a
        different architecture fails loudly rather than leaving part of the encoder at random init.
        """
        state = rename_bioreason_pro_keys(torch.load(path, map_location="cpu"))
        result = self.load_state_dict(state, strict=True)
        logger.info(f"Loaded BioReason-Pro GO encoder weights from {path}: {result}")

    def tokens_per_instance(self) -> int:
        """Slot size: the number of reduced GO tokens."""
        return self.num_tokens

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Encode the whole ontology once and repeat it for each of the ``B`` batch items: (B, num_tokens, 2560)."""
        batch = inputs.shape[0] if torch.is_tensor(inputs) else len(inputs)
        x = self.term_embeddings.to(self.out[0].weight.dtype)
        for layer in self.gat:
            x = self.drop(self.act(layer(x, self.edge_index)))
        x = self.out(x)  # (N, embedding_dim)
        reduced = self.reducer(x.unsqueeze(0))  # (1, num_tokens, embedding_dim)
        return reduced.expand(batch, -1, -1)


__all__ = ["GOGraphEncoder", "CrossAttentionReducer", "parse_obo", "load_go_embeddings", "rename_bioreason_pro_keys"]
