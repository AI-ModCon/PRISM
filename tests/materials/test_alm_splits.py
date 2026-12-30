"""Unit tests for ALM light-dedup and train/eval split-hygiene helpers."""

from __future__ import annotations

import io
import json
import tarfile

import pytest
from src.data.alm_splits import (
    EditSplitFilter,
    TextDedupFilter,
    select_deterministic_eval_keys,
    select_narrative_eval_indices,
    structure_fingerprint,
)

pytestmark = pytest.mark.unit


def _struct(elem: str, a: float = 4.0):
    return {
        "elements": [elem, "O"],
        "lattice_mat": [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]],
        "coords": [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        "cartesian": False,
    }


def test_deterministic_eval_key_selection_is_order_independent():
    keys = [f"rec-{i}" for i in range(50)]
    a = select_deterministic_eval_keys(keys, eval_count=10)
    b = select_deterministic_eval_keys(reversed(keys), eval_count=10)
    assert len(a) == 10 and a == b
    with pytest.raises(ValueError, match="Cannot select"):
        select_deterministic_eval_keys(keys[:5], eval_count=6)


def test_narrative_eval_selection_uses_stable_source_and_row_keys():
    counts = {"source-a": 20, "source-b": 25}
    selected = select_narrative_eval_indices(counts, eval_count=5)
    assert selected == select_narrative_eval_indices(dict(reversed(list(counts.items()))), eval_count=5)
    for source, count in counts.items():
        expected = select_deterministic_eval_keys(
            (f"{source}:{index}" for index in range(count)), eval_count=5
        )
        assert {f"{source}:{index}" for index in selected[source]} == expected
    with pytest.raises(ValueError, match="sample count"):
        select_narrative_eval_indices({"source-a": 4}, eval_count=5)


def test_edit_split_filter_blocks_eval_overlap_and_train_duplicates():
    eval_target = _struct("Fe", 4.1)
    filt = EditSplitFilter(
        eval_row_ids={"eval-1"},
        eval_target_fingerprints={structure_fingerprint(eval_target)},
    )
    # 1. Exact eval row_id dropped.
    assert not filt.keep_train({"row_id": "eval-1", "atoms_struct": _struct("Si")})
    # 2. Different row_id but matching eval target structure dropped.
    assert not filt.keep_train({"row_id": "train-leak", "atoms_struct": _struct("Fe", 4.10001)})
    # 3. Clean training record kept; exact duplicate row_id dropped.
    assert filt.keep_train({"row_id": "train-ok", "atoms_struct": _struct("Na")})
    assert not filt.keep_train({"row_id": "train-ok", "atoms_struct": _struct("Na")})
    assert filt.stats == {
        "kept": 1,
        "dropped_eval_row_id": 1,
        "dropped_eval_target": 1,
        "dropped_train_dup": 1,
    }
    # Resetting epoch allows clean train rows to replay while keeping eval blocks active.
    filt.reset_epoch()
    assert not filt.keep_train({"row_id": "eval-1", "atoms_struct": _struct("Si")})
    assert filt.keep_train({"row_id": "train-ok", "atoms_struct": _struct("Na")})
    assert not filt.keep_train({"row_id": "train-ok", "atoms_struct": _struct("Na")})


def test_cross_bucket_edit_holdout_rejects_targets_from_any_eval_bucket(tmp_path):
    from src.data.omnimodal_builder import _load_cross_bucket_edit_holdout

    for index, bucket in enumerate(("app", "atomtxt", "doping", "ood", "polymorph")):
        path = tmp_path / bucket / "eval"
        path.mkdir(parents=True)
        structure = _struct("Na", 4.0 + index)
        payload = json.dumps({"record": {"row_id": f"eval-{bucket}", "atoms_struct": structure}}).encode()
        with tarfile.open(path / "shard-000000.tar", "w") as archive:
            member = tarfile.TarInfo("000000.json")
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
    holdout = _load_cross_bucket_edit_holdout(tmp_path)
    assert not holdout.keep_train({"row_id": "unrelated", "atoms_struct": structure})
    assert not holdout.keep_train({"row_id": "eval-app", "atoms_struct": None})
    assert holdout.keep_train({"row_id": "new", "atoms_struct": None})


def test_cross_bucket_edit_holdout_requires_all_eval_shards(tmp_path):
    from src.data.omnimodal_builder import _load_cross_bucket_edit_holdout

    with pytest.raises(FileNotFoundError, match="held-out shards"):
        _load_cross_bucket_edit_holdout(tmp_path)


def test_text_dedup_filter_deduplicates_exact_pairs_and_keeps_reasoning():
    camel = TextDedupFilter("camel")
    rec = {"message_1": "Q?", "message_2": "<think>trace</think> A."}
    assert camel.keep(rec)
    assert not camel.keep(rec)
    assert (camel.kept, camel.dropped) == (1, 1)

    arxiv = TextDedupFilter("arxiv")
    assert arxiv.keep({"title": "T1", "abstract": "A1"})
    assert arxiv.keep({"title": "T2", "abstract": "A1"})
    assert not arxiv.keep({"title": "T1", "abstract": "A1"})
    assert (arxiv.kept, arxiv.dropped) == (2, 1)
