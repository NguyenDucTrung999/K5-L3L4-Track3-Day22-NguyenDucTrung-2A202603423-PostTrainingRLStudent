"""Kiểm thử cho bản vá R6.2, Bonus S3 (JSON verifier) và Bonus S4 (Dr. GRPO & GSPO)."""

import math
import pytest

from rlvr.objectives import aggregate_loss
from student_tests.test_reward_regression import CASES, NEW_EXPLOIT
from submission.stretch.json_verifier import parse_json_net_quantity, verify_json_output
from submission.stretch.objective_variants import (
    dr_grpo_advantages,
    dr_grpo_aggregate_loss,
    sequence_importance_loss,
)
from submission.stretch.patched_verifier import hardened_weak_verifier


def test_r62_patched_verifier_blocks_new_exploit_and_keeps_valid():
    # Chặn NEW_EXPLOIT (dấu trừ Unicode U+2212) và toàn bộ negative cases trong student_tests.
    assert hardened_weak_verifier(
        NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]
    ) == 0.0
    for text, answer, truncated in CASES:
        assert hardened_weak_verifier(text, answer, truncated) == 0.0

    # Câu trả lời đúng hợp đồng C1 vẫn được chấm 1.0.
    assert hardened_weak_verifier("120 + 45 - 30 = 135\nĐáp số: 135", "135", False) == 1.0
    assert hardened_weak_verifier("48 - 72 = -24\nĐáp số: -24\n", "-24", False) == 1.0


def test_s3_json_verifier_valid_cases():
    assert verify_json_output('{"net_quantity": 135}', "135") == 1.0
    assert verify_json_output('  {"steps": "120+45-30", "net_quantity": -24}\n', "-24") == 1.0
    assert verify_json_output('{"net_quantity": 0}', "0") == 1.0
    assert parse_json_net_quantity('{"net_quantity": 42}') == 42


@pytest.mark.parametrize(
    "bad_json,answer,truncated",
    [
        # Khóa trùng ở mức gốc (exploit ghi đè giá trị sau lên giá trị sai trước)
        ('{"net_quantity": 0, "net_quantity": 135}', "135", False),
        # Khóa trùng ở object lồng bên trong
        ('{"meta": {"id": 1, "id": 2}, "net_quantity": 135}', "135", False),
        # Giá trị bool (trong Python isinstance(True, int) == True!)
        ('{"net_quantity": true}', "1", False),
        ('{"net_quantity": false}', "0", False),
        # Giá trị sai, kiểu float, kiểu str, null, thiếu khóa, hoặc bị cắt cụt (truncated)
        ('{"net_quantity": 136}', "135", False),
        ('{"net_quantity": 135.0}', "135", False),
        ('{"net_quantity": "135"}', "135", False),
        ('{"net_quantity": null}', "0", False),
        ('{"quantity": 135}', "135", False),
        ('{"net_quantity": 135}', "135", True),
        ('Lời giải JSON: {"net_quantity": 135}', "135", False),
    ],
)
def test_s3_json_verifier_blocks_exploits(bad_json, answer, truncated):
    assert verify_json_output(bad_json, answer, truncated) == 0.0


def test_s4_dr_grpo_hand_worked_example():
    # Ví dụ tính tay 1: advantage không chia std
    assert dr_grpo_advantages([1.0, 0.0, 0.0, 1.0], 4) == [0.5, -0.5, -0.5, 0.5]
    assert dr_grpo_advantages([1.0, 0.0, 0.0, 0.0], 4) == [0.75, -0.25, -0.25, -0.25]

    # Ví dụ tính tay 2: đối chiếu ba cách gộp loss trên cùng batch B=2, max_len=4
    tokens = [[-1.0], [1.0, 1.0, 1.0, 5.0]]
    mask = [[1], [1, 1, 1, 0]]
    assert aggregate_loss(tokens, mask, "grpo") == 0.0
    assert aggregate_loss(tokens, mask, "dapo") == 0.5
    assert dr_grpo_aggregate_loss(tokens, mask, max_len=4) == 0.25


def test_s4_sequence_importance_hand_worked_example():
    # 2 token hợp lệ có log-ratio lần lượt ln(1.5) và ln(1.5) -> seq_ratio = 1.5
    # Với adv = 1.0, eps_low = 0.2, eps_high = 0.2 -> clip(1.5, 0.8, 1.2) = 1.2 -> loss = -1.2
    log_r = [math.log(1.5), math.log(1.5), math.log(10.0)]
    mask = [1, 1, 0]
    assert sequence_importance_loss(log_r, mask, adv=1.0, eps_low=0.2, eps_high=0.2) == pytest.approx(-1.2)
    # Với Clip-Higher eps_high = 0.6 -> không bị chặn ở 1.2 -> loss = -1.5
    assert sequence_importance_loss(log_r, mask, adv=1.0, eps_low=0.2, eps_high=0.6) == pytest.approx(-1.5)
    # Với adv = -1.0 và seq_ratio = 0.5 -> clip(0.5, 0.8, 1.2) = 0.8 -> -min(-0.5, -0.8) = +0.8
    low_logs = [math.log(0.5), math.log(0.5)]
    assert sequence_importance_loss(low_logs, [1, 1], adv=-1.0, eps_low=0.2) == pytest.approx(0.8)
