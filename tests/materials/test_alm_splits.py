"""Unit tests for ALM light-dedup and train/eval split-hygiene helpers."""

from __future__ import annotations

import pytest

from src.data.alm_splits import (
    EditSplitFilter,
    TextDedupFilter,
    select_deterministic_eval_keys,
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
