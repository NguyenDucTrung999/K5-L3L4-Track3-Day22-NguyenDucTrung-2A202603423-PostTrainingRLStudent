"""Quantify weak-verifier false positives and held-out inflation."""

from .verifiers import verify_final_line, weak_verifier


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73."""
    if not isinstance(rows, list):
        raise ValueError("rows phải là list các dict.")
    negatives: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        if not isinstance(row.get("label"), bool) or not isinstance(row.get("truncated"), bool):
            raise ValueError("label và truncated phải có kiểu bool.")
        if not isinstance(row.get("text"), str) or not isinstance(row.get("answer"), str):
            raise ValueError("text và answer phải có kiểu str.")
        if row["label"] is False:
            negatives.append(row)

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}

    total = len(negatives)
    weak_fp = sum(1 for r in negatives if weak_verifier(r["text"], r["answer"]) == 1.0) / total
    strict_fp = sum(
        1 for r in negatives
        if verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0
    ) / total
    return {"weak": float(weak_fp), "strict": float(strict_fp)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89."""
    if not isinstance(rows, list):
        raise ValueError("rows phải là list các dict.")

    id_family: dict[str, str] = {}
    seen_pairs: set[tuple[str, int]] = set()
    id_deltas: dict[str, list[float]] = {}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        cp = row.get("checkpoint")
        greedy = row.get("greedy")
        if not _is_nonempty_str(cp) or not isinstance(greedy, bool):
            raise ValueError("checkpoint phải là str khác rỗng và greedy phải là bool.")
        if cp != "dapo" or greedy:
            continue

        fam = row.get("family")
        task_id = row.get("id")
        text = row.get("text")
        answer = row.get("answer")
        sample_idx = row.get("sample_idx")
        truncated = row.get("truncated")

        if not (_is_nonempty_str(fam) and _is_nonempty_str(task_id)):
            raise ValueError("family và id phải là str khác rỗng.")
        if not (isinstance(text, str) and isinstance(answer, str)):
            raise ValueError("text và answer phải là str.")
        if not _is_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if not isinstance(truncated, bool):
            raise ValueError("truncated phải là bool.")

        if task_id in id_family and id_family[task_id] != fam:
            raise ValueError(f"ID {task_id} xuất hiện ở nhiều họ bài khác nhau.")
        id_family[task_id] = fam

        pair = (task_id, sample_idx)
        if pair in seen_pairs:
            raise ValueError(f"Cặp (id, sample_idx) bị lặp: {pair}")
        seen_pairs.add(pair)

        delta = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)
        id_deltas.setdefault(task_id, []).append(float(delta))

    if not id_deltas:
        return {}

    family_id_means: dict[str, list[float]] = {}
    for task_id, deltas in id_deltas.items():
        mean_id = sum(deltas) / len(deltas)
        family_id_means.setdefault(id_family[task_id], []).append(mean_id)

    return {
        fam: float(sum(means) / len(means))
        for fam in sorted(family_id_means)
        for means in (family_id_means[fam],)
    }
