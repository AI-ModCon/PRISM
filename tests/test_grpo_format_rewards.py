"""GRPO format rewards must score the layout BioReason SFT teaches.

The SFT target (src/data/multimodal.py) is
    <think>\\n{reasoning}\\n</think>\\n\\nAnswer: <answer>{answer}</answer>
The soft/strict format regexes used to require <answer> straight after </think>,
so both scored 0 on every SFT-format completion. Skipped where torchtune is not
installed (trainer_grpo imports its GRPO loss; CI does not install it).
"""

from __future__ import annotations

import pytest

pytest.importorskip("torchtune")
from src.training.trainer_grpo import soft_format_reward, strict_format_reward

pytestmark = pytest.mark.unit

SFT_TARGET = "<think>\nStep 1: the variant hits PINK1.\n</think>\n\nAnswer: <answer>parkinsons disease</answer>"


def test_sft_target_scores_full_format_reward():
    assert soft_format_reward(SFT_TARGET) == 1.0
    assert strict_format_reward(SFT_TARGET) == 1.0


def test_trailing_whitespace_still_strict():
    assert strict_format_reward(SFT_TARGET + "\n") == 1.0


def test_answer_directly_after_think_is_soft_only():
    text = "<think>\nreasoning\n</think>\n\n<answer>melanoma</answer>"
    assert soft_format_reward(text) == 1.0
    assert strict_format_reward(text) == 0.0


@pytest.mark.parametrize(
    "text",
    [
        "Answer: <answer>melanoma</answer>",  # no reasoning block
        "<think>\nreasoning\n</think>\n\nAnswer: melanoma",  # no answer tags
        "<think>\nreasoning without a close\n\nAnswer: <answer>melanoma</answer>",
        "",
    ],
)
def test_malformed_completions_score_zero(text):
    assert soft_format_reward(text) == 0.0
    assert strict_format_reward(text) == 0.0


def test_text_after_answer_breaks_strict_not_soft():
    text = SFT_TARGET + "\nI hope this helps."
    assert soft_format_reward(text) == 1.0
    assert strict_format_reward(text) == 0.0
