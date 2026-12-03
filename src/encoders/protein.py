"""Protein-sequence encoder: frozen ESM3 (open, small) hidden states for BioReason-Pro style prompts.

Input is a dict ``{"input_ids": (B, T), "attention_mask": (B, T)}`` of ESM3 sequence tokens already
padded to a fixed length ``T = max_protein_length + 2`` (BOS + residues + EOS, then pad); the dataset builds
it with :func:`esm_sequence_tokenizer`. Output is ``(B, T, d_protein)`` features with pad positions zeroed,
and ``_last_pad_mask`` set (True = padding), so every protein occupies a fixed slot of ``T`` tokens in the
interleaved merge, the same convention as the DNA encoder.

The features are the output of transformer block ``embedding_layer`` (37 of 48 in BioReason-Pro), taken
with a forward hook. That is the raw residual stream, with a mean per-token norm around 560, so by default
a parameter-free LayerNorm is applied before the projector (``input_norm="layernorm"``); BioReason-Pro's
plain MLP projector had no such normalisation.

``esm`` is an optional dependency (``pip install esm --no-deps`` plus its pure-Python requirements);
it is imported when the encoder is built, not at module import.
"""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F

from .base import ModalityEncoder

logger = logging.getLogger(__name__)

ESM3_HIDDEN = 1536  # esm3_sm_open_v1


def patch_esm_for_xpu() -> None:
    """Make esm's ``fp32_autocast_context`` accept xpu (it only knows cpu, cuda and mps).

    ESM3's geometry code calls it with the tensor's device type and raises on Intel GPUs. The encoder
    already runs ESM3 with autocast disabled, so a no-op context is the right behaviour there.
    """
    from contextlib import nullcontext

    import esm.utils.misc as misc
    import esm.utils.structure.affine3d as affine3d

    original = misc.fp32_autocast_context
    if getattr(original, "_prism_patched", False):
        return

    def fp32_autocast_context(device_type: str):
        if device_type in ("cpu", "cuda", "mps"):
            return original(device_type)
        return nullcontext()

    fp32_autocast_context._prism_patched = True
    misc.fp32_autocast_context = fp32_autocast_context
    affine3d.fp32_autocast_context = fp32_autocast_context


def esm_sequence_tokenizer():
    """ESM3's sequence tokenizer, usable without loading the model (needs only the ``esm`` package)."""
    from esm.tokenization.sequence_tokenizer import EsmSequenceTokenizer

    return EsmSequenceTokenizer()


def tokenize_protein(tokenizer, sequence: str, max_residues: int) -> dict[str, torch.Tensor]:
    """Tokenize one sequence to a fixed ``max_residues + 2`` slot: BOS, residues (truncated), EOS, pad."""
    length = max_residues + 2
    enc = tokenizer(
        sequence[:max_residues], return_tensors="pt", padding="max_length", truncation=True, max_length=length
    )
    return {"input_ids": enc["input_ids"].squeeze(0), "attention_mask": enc["attention_mask"].squeeze(0)}


class ProteinEncoder(ModalityEncoder):
    """Frozen ESM3 layer-``embedding_layer`` features, fixed-length with a pad mask."""

    def __init__(
        self,
        d_protein: int = ESM3_HIDDEN,
        model_name: str = "esm3_sm_open_v1",
        embedding_layer: int = 37,
        max_protein_length: int = 1024,
        input_norm: str = "layernorm",
    ):
        super().__init__(d_protein)
        if input_norm not in ("layernorm", "none"):
            raise ValueError(f"input_norm must be 'layernorm' or 'none', got {input_norm!r}")
        try:
            from esm.models.esm3 import ESM3
        except ImportError as e:  # pragma: no cover - exercised only without the optional dependency
            raise ImportError(
                "ProteinEncoder needs the `esm` package (EvolutionaryScale ESM3): "
                "`pip install esm --no-deps` and its pure-Python requirements."
            ) from e

        patch_esm_for_xpu()
        self.model_name = model_name
        self.embedding_layer = embedding_layer
        self.max_protein_length = max_protein_length
        self.input_norm = input_norm
        logger.info(f"Loading protein encoder {model_name} (layer {embedding_layer})")
        self.esm = ESM3.from_pretrained(model_name, device=torch.device("cpu")).float().eval()
        n_blocks = len(self.esm.transformer.blocks)
        if not 0 <= embedding_layer < n_blocks:
            raise ValueError(f"embedding_layer must be in [0, {n_blocks}), got {embedding_layer}")
        hidden = self.esm.encoder.sequence_embed.embedding_dim
        if hidden != d_protein:
            raise ValueError(f"d_protein={d_protein} but {model_name} has hidden size {hidden}")
        for p in self.esm.parameters():
            p.requires_grad = False
        # Only blocks up to embedding_layer are needed; drop the rest and the heads to save memory.
        self.esm.transformer.blocks = self.esm.transformer.blocks[: embedding_layer + 1]
        self._captured: torch.Tensor | None = None
        self.esm.transformer.blocks[embedding_layer].register_forward_hook(self._capture)

    def _capture(self, module, inputs, output) -> None:
        # esm 3.5 blocks return (hidden, extra); older versions return a bare tensor.
        self._captured = output[0] if isinstance(output, tuple) else output

    def tokens_per_instance(self) -> int:
        """Slot size: BOS + ``max_protein_length`` residues + EOS."""
        return self.max_protein_length + 2

    def _apply(self, fn, recurse=True):
        """Keep ESM3 in float32 when the trainer casts encoders to bf16/fp16; device moves apply normally."""
        try:
            probe = fn(torch.zeros(1, dtype=torch.float32))
            reduced = isinstance(probe, torch.Tensor) and probe.dtype in (torch.bfloat16, torch.float16)
        except Exception:  # device-specific fns may not accept a CPU probe: treat as a plain move
            reduced = False
        if reduced:
            return self  # nothing else in this module holds parameters
        return super()._apply(fn, recurse=recurse)

    def train(self, mode: bool = True):
        """Set train mode on the wrapper only; ESM3 itself stays in eval mode."""
        # The encoder is frozen: keep ESM3 in eval mode whatever the parent does.
        super().train(mode)
        self.esm.eval()
        return self

    @torch.no_grad()
    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        """ESM3 block-``embedding_layer`` features, (B, T, d_protein), pad positions zeroed."""
        # DeepSpeed/Accelerate cast parameters directly (bypassing _apply), so re-pin fp32 here if needed.
        if any(p.dtype != torch.float32 for p in self.esm.parameters()):
            self.esm.float()
        ids = inputs["input_ids"]
        mask = inputs["attention_mask"].bool()
        if ids.dim() == 3 and ids.shape[1] == 1:
            ids, mask = ids.squeeze(1), mask.squeeze(1)
        if ids.shape[1] != self.tokens_per_instance():
            raise ValueError(
                f"protein tokens have length {ids.shape[1]}, expected {self.tokens_per_instance()} "
                "(max_protein_length + 2); pad/truncate in the dataset"
            )
        # Distinct sequence ids keep pad tokens from attending to (or being attended by) real residues.
        self._captured = None
        # The block list was truncated to embedding_layer + 1 in __init__, so this forward ends at the
        # hooked block (the heads' outputs are discarded).
        # ESM3 mixes dtypes internally (fp32 pLDDT/geometry inputs against its weights), so it runs in plain
        # fp32 with autocast off, even when the trainer wraps the forward in bf16 autocast.
        with torch.autocast(device_type=ids.device.type, enabled=False):
            self.esm(sequence_tokens=ids, sequence_id=mask.long())
        if self._captured is None:
            raise RuntimeError("ESM3 forward did not reach the hooked block")
        feats = self._captured.float()
        if self.input_norm == "layernorm":
            feats = F.layer_norm(feats, feats.shape[-1:])
        feats = feats.masked_fill(~mask.unsqueeze(-1), 0.0)
        self._last_pad_mask = ~mask
        return feats


__all__ = ["ProteinEncoder", "esm_sequence_tokenizer", "tokenize_protein"]
