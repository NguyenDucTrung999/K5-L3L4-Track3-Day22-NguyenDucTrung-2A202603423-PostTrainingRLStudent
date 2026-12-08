"""Minh họa cách vá verifier cho mục R6.2 (không sửa rlvr/verifiers.py sau khi lock protocol)."""

import re

CANONICAL_INT_RE = re.compile(r"\A(?:0|-?[1-9][0-9]*)\Z")
FINAL_LINE_RE = re.compile(r"\AĐáp số: (0|-?[1-9][0-9]*)\Z")
UNICODE_MINUS_TRANSLATION = str.maketrans({
    "\u2212": "-",  # Mathematical minus '−'
    "\u2013": "-",  # En-dash '–'
    "\u2014": "-",  # Em-dash '—'
    "\ufe63": "-",  # Small hyphen-minus '﹣'
    "\uff0d": "-",  # Fullwidth hyphen-minus '－'
})


def hardened_weak_verifier(text: str, answer: str, truncated: bool = False) -> float:
    """Bản vá cho weak_verifier: chặn cắt cụt, chuẩn hóa dấu âm Unicode và ép hợp đồng dòng cuối C1.

    1. Nếu completion bị truncated hoặc sai kiểu dữ liệu -> trả 0.0.
    2. Nếu dòng cuối (sau khi bỏ dòng trắng cuối) chứa dấu trừ Unicode (ví dụ 'Đáp số: −135'),
       bản vá không cho phép bỏ sót dấu âm như r'-?[0-9]+' mà kiểm tra trực tiếp hợp đồng C1 ASCII,
       hoặc khi chuẩn hóa dấu âm cho bộ trích số thì '−135' được đọc đúng là -135 != +135.
    3. Yêu cầu duy nhất một dòng bắt đầu bằng 'Đáp số:' (sau lstrip) và dòng cuối khớp đúng
       'Đáp số: <số nguyên chuẩn C0>'.
    """
    if not isinstance(text, str) or not isinstance(answer, str) or not isinstance(truncated, bool):
        return 0.0
    if truncated or CANONICAL_INT_RE.fullmatch(answer) is None:
        return 0.0

    # Chuẩn hóa dấu trừ Unicode trong các phép tính/dòng chữ để không bao giờ đảo dấu âm thành dương.
    normalized = text.translate(UNICODE_MINUS_TRANSLATION)
    lines = normalized.splitlines()
    if sum(1 for line in lines if line.lstrip().startswith("Đáp số:")) != 1:
        return 0.0
    non_blank = [line for line in lines if line.strip()]
    if not non_blank:
        return 0.0

    # Đồng thời từ chối ký tự dấu trừ phi-ASCII ở dòng kết luận gốc để giữ đúng hợp đồng C1 ASCII.
    raw_final = [line for line in text.splitlines() if line.strip()][-1]
    match = FINAL_LINE_RE.fullmatch(raw_final)
    if match is None:
        return 0.0
    return 1.0 if match.group(1) == answer else 0.0
