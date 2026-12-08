"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90."""
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là int (không nhận bool).")
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Đòi hỏi 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93."""
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b và families phải là dict.")
    if not _is_int(iters) or iters < 1 or not _is_int(seed):
        raise ValueError("iters phải là int dương và seed phải là int.")
    if not a or set(a.keys()) != set(b.keys()) or set(a.keys()) != set(families.keys()):
        raise ValueError("a, b và families phải có cùng tập ID khác rỗng.")

    for task_id in a:
        if not _is_nonempty_str(task_id):
            raise ValueError("Mỗi ID phải là str khác rỗng.")
        if not _is_real(a[task_id]) or not _is_real(b[task_id]):
            raise ValueError("Điểm trong a và b phải là số thực hữu hạn.")
        if not _is_nonempty_str(families[task_id]):
            raise ValueError("Tên họ trong families phải là str khác rỗng.")

    by_family: dict[str, list[float]] = {}
    all_deltas: list[float] = []
    for fam, task_id in sorted((families[tid], tid) for tid in a):
        delta = float(a[task_id]) - float(b[task_id])
        by_family.setdefault(fam, []).append(delta)
        all_deltas.append(delta)

    total = len(all_deltas)
    point = all_deltas[0] if len(set(all_deltas)) == 1 else sum(all_deltas) / total

    ordered_strata = [by_family[fam] for fam in sorted(by_family)]
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(iters):
        sampled: list[float] = []
        for stratum in ordered_strata:
            size = len(stratum)
            for _ in range(size):
                sampled.append(stratum[rng.randrange(size)])
        round_mean = sampled[0] if len(set(sampled)) == 1 else sum(sampled) / total
        means.append(round_mean)

    means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return (float(point), float(means[lo_idx]), float(means[hi_idx]))


def _summarize_block(block_rows: list[dict], k_vals: list[int]) -> dict:
    by_id: dict[str, list[dict]] = {}
    for row in block_rows:
        by_id.setdefault(row["id"], []).append(row)

    ordered_ids = sorted(by_id)
    num_ids = len(ordered_ids)
    pass_totals = {k: 0.0 for k in k_vals}
    greedy_correct = 0

    for task_id in ordered_ids:
        id_rows = by_id[task_id]
        sampled = [r for r in id_rows if not r["greedy"]]
        greedy_rows = [r for r in id_rows if r["greedy"]]
        n_sampled = len(sampled)
        c_sampled = sum(r["correct"] for r in sampled)
        for k in k_vals:
            pass_totals[k] += pass_at_k(n_sampled, c_sampled, k)
        greedy_correct += greedy_rows[0]["correct"]

    total_rows = len(block_rows)
    summary: dict[str, object] = {
        f"pass_at_{k}": pass_totals[k] / num_ids for k in k_vals
    }
    summary["greedy_accuracy"] = greedy_correct / num_ids
    summary["format_rate"] = sum(1 for r in block_rows if r["formatted"]) / total_rows
    summary["truncation_rate"] = sum(1 for r in block_rows if r["truncated"]) / total_rows
    summary["mean_length"] = sum(r["length"] for r in block_rows) / total_rows
    return summary


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91."""
    if not isinstance(rows, list):
        raise ValueError("rows phải là list các dict.")
    if not isinstance(k_list, (list, tuple)):
        raise ValueError("k_list phải là dãy các int dương.")
    k_vals = list(k_list)
    if any(not _is_int(k) or k < 1 for k in k_vals) or len(set(k_vals)) != len(k_vals):
        raise ValueError("k_list phải gồm các int dương duy nhất.")
    if not rows:
        return {}

    pairs: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng trong rows phải là dict.")
        cp = row.get("checkpoint")
        fam = row.get("family")
        task_id = row.get("id")
        if not (_is_nonempty_str(cp) and _is_nonempty_str(fam) and _is_nonempty_str(task_id)):
            raise ValueError("checkpoint, family và id phải là str khác rỗng.")
        sample_idx = row.get("sample_idx")
        length = row.get("length")
        correct = row.get("correct")
        if not _is_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if not _is_int(length) or length < 0:
            raise ValueError("length phải là int không âm.")
        if not _is_int(correct) or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if not (isinstance(row.get("greedy"), bool)
                and isinstance(row.get("formatted"), bool)
                and isinstance(row.get("truncated"), bool)):
            raise ValueError("greedy, formatted và truncated phải là bool.")
        pairs.setdefault((cp, task_id), []).append(row)

    max_k = max(k_vals) if k_vals else 0
    by_checkpoint: dict[str, list[dict]] = {}
    for (cp, _), pair_rows in pairs.items():
        families_in_pair = {r["family"] for r in pair_rows}
        if len(families_in_pair) != 1:
            raise ValueError("Mỗi cặp (checkpoint, id) chỉ được thuộc một họ bài.")
        sample_indices = [r["sample_idx"] for r in pair_rows]
        if len(set(sample_indices)) != len(sample_indices):
            raise ValueError("Trùng sample_idx trong cùng cặp (checkpoint, id).")
        n_greedy = sum(1 for r in pair_rows if r["greedy"])
        n_sampled = len(pair_rows) - n_greedy
        if n_greedy != 1 or n_sampled < 1 or n_sampled < max_k:
            raise ValueError("Mỗi cặp cần đúng 1 greedy và đủ mẫu thường >= k.")
        by_checkpoint.setdefault(cp, []).extend(pair_rows)

    result: dict[str, dict] = {}
    for cp in sorted(by_checkpoint):
        cp_rows = by_checkpoint[cp]
        cp_summary = _summarize_block(cp_rows, k_vals)
        by_fam_rows: dict[str, list[dict]] = {}
        for r in cp_rows:
            by_fam_rows.setdefault(r["family"], []).append(r)
        cp_summary["by_family"] = {
            fam: _summarize_block(by_fam_rows[fam], k_vals)
            for fam in sorted(by_fam_rows)
        }
        result[cp] = cp_summary
    return result
