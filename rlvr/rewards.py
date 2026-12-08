"""Conversational reward callbacks for TRL."""

from .verifiers import parse_final_line, verify_final_line


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _extract_contents(completions) -> list[str]:
    if not isinstance(completions, list):
        raise ValueError("completions phải là list các hội thoại.")
    contents: list[str] = []
    for item in completions:
        if not isinstance(item, list) or len(item) != 1:
            raise ValueError("Mỗi completion phải là list gồm đúng một message.")
        msg = item[0]
        if not isinstance(msg, dict) or not isinstance(msg.get("content"), str):
            raise ValueError("Message phải là dict có trường content kiểu str.")
        if "role" in msg and not isinstance(msg["role"], str):
            raise ValueError("Trường role (nếu có) phải là str.")
        contents.append(msg["content"])
    return contents


def _validate_completion_ids(completion_ids) -> None:
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là list các list token ID.")
    for ids in completion_ids:
        if not isinstance(ids, list) or any(not _is_int(tok) or tok < 0 for tok in ids):
            raise ValueError("Mỗi completion_ids[i] phải là list các int không âm.")


def _collect_eos_ids(kwargs: dict) -> set[int]:
    eos_set: set[int] = set()
    eos_single = kwargs.get("eos_token_id", None)
    if eos_single is not None:
        if not _is_int(eos_single) or eos_single < 0:
            raise ValueError("eos_token_id phải là int không âm hoặc None.")
        eos_set.add(eos_single)
    eos_many = kwargs.get("eos_token_ids", None)
    if eos_many is not None:
        if not isinstance(eos_many, (list, tuple, set, frozenset)):
            raise ValueError("eos_token_ids phải là dãy các int không âm hoặc None.")
        for tok in eos_many:
            if not _is_int(tok) or tok < 0:
                raise ValueError("Mỗi phần tử trong eos_token_ids phải là int không âm.")
            eos_set.add(tok)
    return eos_set


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Trả điểm C1 theo thứ tự batch, xem slide 79."""
    contents = _extract_contents(completions)
    if not isinstance(answer, list):
        raise ValueError("answer phải là list chuỗi đáp án.")
    _validate_completion_ids(completion_ids)
    if not (len(contents) == len(answer) == len(completion_ids)):
        raise ValueError("completions, answer và completion_ids phải có cùng độ dài.")
    if any(not isinstance(ans, str) for ans in answer):
        raise ValueError("Mỗi phần tử của answer phải là str.")

    max_len = kwargs.get("max_len", 128)
    if not _is_int(max_len) or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    eos_ids = _collect_eos_ids(kwargs)

    scores: list[float] = []
    for text, ans, ids in zip(contents, answer, completion_ids):
        truncated = len(ids) >= max_len and (not eos_ids or not any(tok in eos_ids for tok in ids))
        scores.append(float(verify_final_line(text, ans, truncated)))
    return scores


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79."""
    contents = _extract_contents(completions)
    return [0.1 if parse_final_line(text) is not None else 0.0 for text in contents]


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64."""
    _validate_completion_ids(completion_ids)
    if not _is_int(max_len) or not _is_int(cache) or not (1 <= cache <= max_len):
        raise ValueError("max_len và cache phải là int thỏa 1 <= cache <= max_len.")

    start = max_len - cache
    penalties: list[float] = []
    for ids in completion_ids:
        length = len(ids)
        if length <= start:
            penalties.append(0.0)
        elif length >= max_len:
            penalties.append(-1.0)
        else:
            penalties.append((start - length) / cache)
    return penalties
