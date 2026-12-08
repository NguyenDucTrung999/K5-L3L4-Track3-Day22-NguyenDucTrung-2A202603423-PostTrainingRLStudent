"""Split tasks and calibrate offline group sampling."""

import copy
import json
import math

from .prompting import prompt_hash

VALID_SPLITS = ("train_pool", "dev", "heldout")
SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _tokenize_expr(expr: str) -> list[tuple[str, str, int, int]]:
    tokens: list[tuple[str, str, int, int]] = []
    i = 0
    length = len(expr)
    while i < length:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch in "+-*()":
            tokens.append((ch, ch, i, i + 1))
            i += 1
            continue
        if "0" <= ch <= "9":
            j = i + 1
            while j < length and "0" <= expr[j] <= "9":
                j += 1
            tokens.append(("NUM", expr[i:j], i, j))
            i = j
            continue
        raise ValueError(f"Ký tự biểu thức không hợp lệ: {ch!r}")
    if not tokens:
        raise ValueError("Biểu thức rỗng.")
    return tokens


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("Biểu thức phải có kiểu str.")
    tokens = _tokenize_expr(expr)
    pos = 0

    def parse_expr() -> str:
        nonlocal pos
        left = parse_term()
        while pos < len(tokens) and tokens[pos][0] in ("+", "-"):
            op = tokens[pos][0]
            pos += 1
            right = parse_term()
            if op == "+" and left > right:
                left, right = right, left
            left = f"({left}{op}{right})"
        return left

    def parse_term() -> str:
        nonlocal pos
        left = parse_factor()
        while pos < len(tokens) and tokens[pos][0] == "*":
            pos += 1
            right = parse_factor()
            if left > right:
                left, right = right, left
            left = f"({left}*{right})"
        return left

    def parse_factor() -> str:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("Thiếu toán hạng trong biểu thức.")
        kind, text, _, end = tokens[pos]
        if kind == "(":
            pos += 1
            inner = parse_expr()
            if pos >= len(tokens) or tokens[pos][0] != ")":
                raise ValueError("Thiếu dấu đóng ngoặc.")
            pos += 1
            return inner
        if kind == "NUM":
            pos += 1
            return str(int(text))
        # Chỉ cho phép dấu âm một ngôi đứng liền ngay trước literal số nguyên.
        if kind == "-" and pos + 1 < len(tokens) and tokens[pos + 1][0] == "NUM" and end == tokens[pos + 1][2]:
            num_text = tokens[pos + 1][1]
            pos += 2
            return str(-int(num_text))
        raise ValueError("Cú pháp biểu thức không hợp lệ.")

    canonical = parse_expr()
    if pos != len(tokens):
        raise ValueError("Phần dư cú pháp không hợp lệ trong biểu thức.")
    return canonical


def _validate_prompt(prompt) -> str:
    if not isinstance(prompt, list) or not prompt:
        raise ValueError("Prompt phải là danh sách message khác rỗng.")
    for msg in prompt:
        if not isinstance(msg, dict) or not isinstance(msg.get("content"), str):
            raise ValueError("Mỗi message trong prompt phải là dict có trường content kiểu str.")
        if "role" in msg and not _is_nonempty_str(msg["role"]):
            raise ValueError("Trường role của message phải là str khác rỗng.")
    try:
        return prompt_hash(prompt)
    except (TypeError, ValueError) as exc:
        raise ValueError("Prompt không thể tuần tự hóa JSON hợp lệ.") from exc


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95."""
    if not isinstance(rows, list):
        raise ValueError("rows phải là list các dict.")
    if not isinstance(heldout_families, (tuple, list, set, frozenset)):
        raise ValueError("heldout_families phải là tập/dãy tên họ bài.")
    heldout_set = set()
    for fam in heldout_families:
        if not _is_nonempty_str(fam):
            raise ValueError("Tên họ trong heldout_families phải là str khác rỗng.")
        heldout_set.add(fam)

    prepared = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong rows phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        orig_split = row.get("split")
        if not _is_nonempty_str(task_id) or not _is_nonempty_str(family):
            raise ValueError("id và family phải là str khác rỗng.")
        if not isinstance(expr, str):
            raise ValueError("expr phải là str.")
        if not isinstance(orig_split, str) or orig_split not in VALID_SPLITS:
            raise ValueError("split đầu vào phải thuộc train_pool, dev hoặc heldout.")

        target_split = "heldout" if family in heldout_set else orig_split
        if family not in heldout_set and orig_split == "heldout":
            raise ValueError("Họ ngoài heldout_families chỉ được thuộc train_pool hoặc dev.")

        fingerprint = expr_fingerprint(expr)
        p_hash = _validate_prompt(row.get("prompt"))
        try:
            canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("Dòng dữ liệu không chuyển được sang JSON chuẩn.") from exc

        prepared.append((
            task_id,
            SPLIT_PRIORITY[target_split],
            SPLIT_PRIORITY[orig_split],
            canonical_json,
            target_split,
            p_hash,
            fingerprint,
            row,
        ))

    # Duyệt theo id tăng dần; khi trùng id, ưu tiên heldout -> dev -> train_pool rồi JSON chuẩn.
    prepared.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

    splits: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fingerprints: set[str] = set()

    for task_id, _, _, _, target_split, p_hash, fingerprint, row in prepared:
        if task_id in seen_ids or p_hash in seen_prompts or fingerprint in seen_fingerprints:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(p_hash)
        seen_fingerprints.add(fingerprint)
        splits[target_split].append(copy.deepcopy(row))

    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62."""
    if not _is_real(p) or not (0.0 <= p <= 1.0):
        raise ValueError("p phải là số hữu hạn trong đoạn [0, 1].")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là số nguyên dương (không nhận bool).")
    if G == 1 or p == 0.0 or p == 1.0:
        return 1.0
    return float((p ** G) + ((1.0 - p) ** G))


def _validate_passrates(passrates: list[dict]) -> dict[str, dict]:
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list các dict.")
    by_id: dict[str, dict] = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong passrates phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not _is_nonempty_str(task_id) or not _is_nonempty_str(family):
            raise ValueError("id và family trong passrates phải là str khác rỗng.")
        if task_id in by_id:
            raise ValueError(f"ID bị trùng trong passrates: {task_id}")
        if not _is_int(c) or not (0 <= c <= 8):
            raise ValueError("c phải là int trong đoạn [0, 8].")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError("Trường n trong passrates (nếu có) phải bằng 8.")
        by_id[task_id] = row
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95."""
    _validate_passrates(passrates)
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _is_int(lo) or not _is_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo và hi phải là int thỏa 0 <= lo <= hi <= 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")

    eligible = [row for row in passrates if lo <= row["c"] <= hi]
    if len(eligible) < n:
        raise ValueError("Số bài đủ điều kiện nhỏ hơn n.")
    if n == 0:
        return []

    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    by_family: dict[str, list[str]] = {}
    for row in eligible:
        by_family.setdefault(row["family"], []).append(row["id"])
    families = sorted(by_family)
    cursors = {fam: 0 for fam in families}
    selected: list[str] = []
    while len(selected) < n:
        for fam in families:
            idx = cursors[fam]
            if idx < len(by_family[fam]):
                selected.append(by_family[fam][idx])
                cursors[fam] = idx + 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57."""
    by_id = _validate_passrates(passrates)
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int ít nhất 1.")
    if not isinstance(ids, list):
        raise ValueError("ids phải là list các chuỗi ID.")

    seen: set[str] = set()
    probs: list[float] = []
    for task_id in ids:
        if not _is_nonempty_str(task_id):
            raise ValueError("Mỗi ID trong ids phải là str khác rỗng.")
        if task_id in seen or task_id not in by_id:
            raise ValueError(f"ID bị lặp hoặc không tồn tại trong passrates: {task_id}")
        seen.add(task_id)
        probs.append(zero_std_prob(by_id[task_id]["c"] / 8.0, G))

    if not probs:
        return 0.0
    return sum(probs) / len(probs)
