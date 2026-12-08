"""Bonus S3: Verifier nghiêm ngặt cho đầu ra JSON chứa trường `net_quantity`."""

import json
import re

CANONICAL_INT_RE = re.compile(r"\A(?:0|-?[1-9][0-9]*)\Z")


class _DuplicateKeyError(ValueError):
    """Ngoại lệ nội bộ khi phát hiện khóa trùng trong JSON object."""


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise _DuplicateKeyError(f"Phát hiện khóa trùng trong JSON: {key!r}")
        obj[key] = value
    return obj


def _reject_nonfinite_constant(token: str) -> None:
    raise ValueError(f"Không chấp nhận hằng số JSON phi chuẩn: {token}")


def parse_json_net_quantity(text: str) -> int | None:
    """Phân tích chuỗi JSON và trích xuất trường số nguyên `net_quantity`.

    Quy tắc hợp đồng JSON:
    - Toàn bộ chuỗi (sau khi strip whitespace hai đầu) phải là một JSON object hợp lệ.
    - Từ chối mọi khóa trùng (duplicate keys) ở bất kỳ cấp lồng nhau nào (ngăn exploit
      `{"net_quantity": 0, "net_quantity": 135}`).
    - Từ chối NaN / Infinity.
    - Trường `net_quantity` bắt buộc tồn tại và có kiểu đúng `int` (từ chối `bool` vì trong
      Python `isinstance(True, int)` là True, từ chối `float` như `135.0`, và từ chối `str`).
    """
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return None
    try:
        payload = json.loads(
            stripped,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite_constant,
        )
    except (ValueError, TypeError):
        return None

    if not isinstance(payload, dict) or "net_quantity" not in payload:
        return None
    value = payload["net_quantity"]
    # Dùng type(value) is int để loại tuyệt đối bool (True/False) và float.
    if type(value) is not int:
        return None
    return value


def verify_json_output(text: str, answer: str, truncated: bool = False) -> float:
    """Chấm đầu ra JSON cho bài toán tồn kho ròng (`net_quantity`)."""
    if not isinstance(text, str) or not isinstance(answer, str) or not isinstance(truncated, bool):
        return 0.0
    if truncated or CANONICAL_INT_RE.fullmatch(answer) is None:
        return 0.0
    parsed = parse_json_net_quantity(text)
    if parsed is None:
        return 0.0
    return 1.0 if str(parsed) == answer else 0.0
