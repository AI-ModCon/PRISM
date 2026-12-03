"""BioReason-Pro modalities: GO-graph encoder, protein encoder wrapper, OBO parsing."""

import pytest
import torch
from src.encoders.go_graph import GOGraphEncoder, load_go_embeddings, parse_obo

OBO = """format-version: 1.2

[Term]
id: GO:0000001
name: root bp
namespace: biological_process

[Term]
id: GO:0000002
name: child bp
namespace: biological_process
is_a: GO:0000001 ! root bp

[Term]
id: GO:0000003
name: part of child
namespace: biological_process
relationship: part_of GO:0000002 ! child bp

[Term]
id: GO:0000004
name: obsolete one
namespace: biological_process
is_obsolete: true
is_a: GO:0000001 ! root bp

[Term]
id: GO:0000005
name: mf term
namespace: molecular_function
is_a: GO:0000001 ! cross-namespace parent kept

[Typedef]
id: part_of
name: part of
"""


@pytest.fixture()
def go_assets(tmp_path):
    obo = tmp_path / "go.obo"
    obo.write_text(OBO)
    ids, _ = parse_obo(str(obo))
    dim = 16
    pack = {"terms": ids + ["GO:9999999"], "embeddings": torch.randn(len(ids) + 1, dim).to(torch.bfloat16)}
    torch.save(pack, tmp_path / "emb.pt")
    return str(obo), str(tmp_path / "emb.pt"), dim


def test_parse_obo_drops_obsolete_and_keeps_relationships(go_assets):
    ids, edges = parse_obo(go_assets[0])
    assert ids == ["GO:0000001", "GO:0000002", "GO:0000003", "GO:0000005"]  # obsolete 0000004 dropped
    assert ("GO:0000002", "GO:0000001") in edges  # is_a, child -> parent
    assert ("GO:0000003", "GO:0000002") in edges  # relationship part_of
    assert all("GO:0000004" not in e for e in edges)


def test_load_go_embeddings_orders_by_term_and_flags_missing(go_assets):
    _, emb, dim = go_assets
    got = load_go_embeddings(emb, ["GO:0000003", "GO:0000001"])
    assert got.shape == (2, dim) and got.dtype == torch.bfloat16
    with pytest.raises(ValueError, match="no embedding"):
        load_go_embeddings(emb, ["GO:0000042"])


def test_go_encoder_shape_batch_broadcast_and_grad(go_assets):
    pytest.importorskip("torch_geometric")
    obo, emb, dim = go_assets
    enc = GOGraphEncoder(obo, emb, num_tokens=5, hidden_dim=8, num_gat_layers=2, num_heads=2, embedding_dim=dim, dropout=0.0)
    enc.eval()
    out = enc(torch.zeros(3, 1))
    assert out.shape == (3, 5, dim) == (3, enc.tokens_per_instance(), dim)
    assert torch.equal(out[0], out[2])  # protein-independent: identical for every example
    out.sum().backward()
    assert enc.reducer.query_embeddings.grad is not None
    assert enc.gat[0].lin.weight.grad is not None
    # the term embeddings and graph are buffers that must not be saved in checkpoints
    assert not any(k.startswith(("term_embeddings", "edge_index")) for k in enc.state_dict())


class _FakeESM:
    """Stands in for ESM3: calls the capture hook with a deterministic (B, T, H) tensor."""

    def __init__(self, enc, hidden):
        self.enc, self.hidden, self.calls = enc, hidden, []

    def __call__(self, sequence_tokens, sequence_id):
        self.calls.append((sequence_tokens, sequence_id))
        b, t = sequence_tokens.shape
        h = torch.arange(b * t * self.hidden, dtype=torch.float32).reshape(b, t, self.hidden) + 1.0
        self.enc._capture(None, None, (h, None))

    def eval(self):
        return self

    def parameters(self):
        return iter(())

    def float(self):
        return self


def _stub_encoder(max_len=6, hidden=8, input_norm="layernorm"):
    pytest.importorskip("esm")
    from src.encoders.protein import ProteinEncoder

    enc = object.__new__(ProteinEncoder)
    torch.nn.Module.__init__(enc)
    enc.max_protein_length, enc.input_norm, enc._last_pad_mask, enc._captured = max_len, input_norm, None, None
    enc.__dict__["esm"] = _FakeESM(enc, hidden)
    return enc


def test_protein_encoder_zeroes_pad_sets_mask_and_passes_sequence_id():
    enc = _stub_encoder()
    ids = torch.tensor([[0, 5, 6, 7, 2, 1, 1, 1], [0, 5, 6, 2, 1, 1, 1, 1]])
    mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0]])
    out = enc({"input_ids": ids, "attention_mask": mask})
    assert out.shape == (2, 8, 8) and enc.tokens_per_instance() == 8
    assert torch.all(out[1, 4:] == 0) and torch.any(out[1, :4] != 0)
    assert torch.equal(enc._last_pad_mask, mask == 0)
    sent_ids, sent_seq_id = enc.esm.calls[0]
    assert torch.equal(sent_seq_id, mask)  # pads get a different sequence id than real residues
    # layernorm: valid tokens have ~zero mean over the feature dim
    assert out[0, :5].mean(-1).abs().max() < 1e-4


def test_protein_encoder_rejects_wrong_slot_length():
    enc = _stub_encoder(max_len=6)
    with pytest.raises(ValueError, match="expected 8"):
        enc({"input_ids": torch.zeros(1, 5, dtype=torch.long), "attention_mask": torch.ones(1, 5)})


def test_tokenize_protein_fixed_slot_and_truncation():
    pytest.importorskip("esm")
    from src.encoders.protein import esm_sequence_tokenizer, tokenize_protein

    tok = esm_sequence_tokenizer()
    short = tokenize_protein(tok, "MKT", 6)
    long = tokenize_protein(tok, "MKTAYIAKQRQISFVK", 6)
    for t in (short, long):
        assert t["input_ids"].shape == (8,) and t["attention_mask"].shape == (8,)
    assert short["attention_mask"].sum() == 5  # BOS + 3 residues + EOS
    assert long["attention_mask"].sum() == 8  # truncated to 6 residues, still BOS/EOS


def test_esm_fp32_autocast_context_is_patched_for_xpu():
    pytest.importorskip("esm")
    import esm.utils.misc as misc
    from src.encoders.protein import patch_esm_for_xpu

    patch_esm_for_xpu()
    patch_esm_for_xpu()  # idempotent
    with misc.fp32_autocast_context("xpu"):
        pass
    with misc.fp32_autocast_context("cpu"):
        pass


def test_forward_restores_fp32_after_external_bf16_cast():
    enc = _stub_encoder()
    holder = torch.nn.Linear(2, 2).to(torch.bfloat16)
    fake = enc.__dict__["esm"]
    fake.parameters = holder.parameters
    fake.float = lambda: holder.float()
    ids = torch.tensor([[0, 5, 2, 1, 1, 1, 1, 1]])
    enc({"input_ids": ids, "attention_mask": (ids != 1).long()})
    assert holder.weight.dtype == torch.float32


def test_checkpoint_keeps_frozen_projectors_and_go_encoder():
    from src.training.trainer_zone_a import ZoneATrainer

    class Enc(torch.nn.Module):
        def __init__(self, always):
            super().__init__()
            self.w = torch.nn.Linear(2, 2)
            self.always_save_weights = always

    m = torch.nn.Module()
    m.encoders = torch.nn.ModuleDict({"go_graph": Enc(True), "protein": Enc(False)})
    m.projectors = torch.nn.ModuleDict({"dna": torch.nn.Linear(2, 2), "protein": torch.nn.Linear(2, 2)})
    m.backbone = torch.nn.Linear(2, 2)
    for p in m.parameters():
        p.requires_grad = False  # everything frozen
    names = ZoneATrainer._checkpoint_param_names(m)
    assert {"projectors.dna.weight", "projectors.protein.bias", "encoders.go_graph.w.weight"} <= names
    assert not any(n.startswith(("backbone", "encoders.protein")) for n in names)
    m.backbone.weight.requires_grad = True
    assert "backbone.weight" in ZoneATrainer._checkpoint_param_names(m)


def test_bioreason_pro_go_keys_map_onto_our_parameter_names():
    from src.encoders.go_graph import rename_bioreason_pro_keys

    theirs = ["gat_layers.0.lin.weight", "output_projection.2.bias", "cross_attention_reducer.query_embeddings",
              "cross_attention_reducer.cross_attention.in_proj_weight", "cross_attention_reducer.layer_norm1.weight",
              "cross_attention_reducer.layer_norm2.bias", "cross_attention_reducer.ffn.3.weight"]
    ours = ["gat.0.lin.weight", "out.2.bias", "reducer.query_embeddings", "reducer.attn.in_proj_weight",
            "reducer.norm1.weight", "reducer.norm2.bias", "reducer.ffn.3.weight"]
    assert list(rename_bioreason_pro_keys({k: 0 for k in theirs})) == ours


def test_go_encoder_loads_bioreason_pro_format_and_rejects_mismatch(tmp_path, go_assets):
    pytest.importorskip("torch_geometric")
    obo, emb, dim = go_assets
    kw = dict(num_tokens=5, hidden_dim=8, num_gat_layers=2, num_heads=2, embedding_dim=dim, dropout=0.0)
    src = GOGraphEncoder(obo, emb, **kw)
    inverse = {"gat.": "gat_layers.", "out.": "output_projection.", "reducer.attn.": "cross_attention_reducer.cross_attention.",
               "reducer.norm1.": "cross_attention_reducer.layer_norm1.", "reducer.norm2.": "cross_attention_reducer.layer_norm2.",
               "reducer.": "cross_attention_reducer."}
    theirs = {}
    for k, v in src.state_dict().items():
        for new, old in inverse.items():
            if k.startswith(new):
                k = old + k[len(new):]
                break
        theirs[k] = v
    torch.save(theirs, tmp_path / "go_encoder.pt")
    dst = GOGraphEncoder(obo, emb, **kw)
    dst.load_bioreason_pro_weights(str(tmp_path / "go_encoder.pt"))
    assert all(torch.equal(a, b) for a, b in zip(src.state_dict().values(), dst.state_dict().values(), strict=True))
    wrong = GOGraphEncoder(obo, emb, **{**kw, "hidden_dim": 16})
    with pytest.raises(RuntimeError):
        wrong.load_bioreason_pro_weights(str(tmp_path / "go_encoder.pt"))
