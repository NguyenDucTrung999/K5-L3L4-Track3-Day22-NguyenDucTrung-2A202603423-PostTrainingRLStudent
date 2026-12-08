"""Scalar exercises for grouped policy objectives."""

import math

ZERO_STD_THRESHOLD = 1e-8


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _sample_std(values: list[float]) -> float:
    n = len(values)
    if n <= 1 or len(set(values)) <= 1:
        return 0.0
    mean_val = sum(values) / n
    variance = sum((x - mean_val) ** 2 for x in values) / (n - 1)
    return math.sqrt(variance)


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57."""
    if not isinstance(rewards, list) or any(not _is_real(r) for r in rewards):
        raise ValueError("rewards phải là list các số thực hữu hạn (không nhận bool).")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int dương.")
    if not isinstance(scale, str) or scale not in ("group", "batch", "none"):
        raise ValueError("scale phải thuộc group, batch hoặc none.")
    if not _is_real(eps) or eps < 0.0:
        raise ValueError("eps phải là số hữu hạn không âm.")
    if len(rewards) % G != 0:
        raise ValueError("Độ dài rewards phải là bội của G.")
    if not rewards:
        return ([], 0.0)

    float_rewards = [float(r) for r in rewards]
    batch_std = _sample_std(float_rewards) if scale == "batch" else 0.0
    num_groups = len(float_rewards) // G
    zero_std_count = 0
    advantages: list[float] = []

    for g in range(num_groups):
        group = float_rewards[g * G : (g + 1) * G]
        mean_g = group[0] if len(set(group)) == 1 else sum(group) / G
        std_g = _sample_std(group)

        observed_std = batch_std if scale == "batch" else std_g
        if observed_std <= ZERO_STD_THRESHOLD:
            zero_std_count += 1

        if scale == "group":
            denom = std_g + float(eps)
        elif scale == "batch":
            denom = batch_std + float(eps)
        else:
            denom = 1.0

        for val in group:
            if denom == 0.0:
                adv = 0.0
            else:
                adv = (val - mean_g) / denom
                if adv == 0.0:
                    adv = 0.0
            advantages.append(float(adv))

    return (advantages, zero_std_count / num_groups)


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61."""
    if not _is_real(ratio) or ratio < 0.0:
        raise ValueError("ratio phải là số hữu hạn không âm.")
    if not _is_real(adv):
        raise ValueError("adv phải là số hữu hạn.")
    if not _is_real(eps_low) or eps_low < 0.0:
        raise ValueError("eps_low phải là số hữu hạn không âm.")
    if eps_high is None:
        high = float(eps_low)
    elif not _is_real(eps_high) or eps_high < 0.0:
        raise ValueError("eps_high phải là số hữu hạn không âm hoặc None.")
    else:
        high = float(eps_high)

    r_val = float(ratio)
    a_val = float(adv)
    clipped = min(max(r_val, 1.0 - float(eps_low)), 1.0 + high)
    loss = -min(r_val * a_val, clipped * a_val)
    return 0.0 if loss == 0.0 else float(loss)


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63."""
    if not isinstance(loss_type, str) or loss_type not in ("grpo", "dapo"):
        raise ValueError("loss_type phải là grpo hoặc dapo.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là hai list có cùng số hàng.")

    for tok_row, mask_row in zip(per_token, mask):
        if not isinstance(tok_row, list) or not isinstance(mask_row, list) or len(tok_row) != len(mask_row):
            raise ValueError("Mỗi hàng của per_token và mask phải là list cùng độ dài.")
        for tok, m_val in zip(tok_row, mask_row):
            if not _is_real(tok):
                raise ValueError("Giá trị token loss phải là số thực hữu hạn.")
            if not _is_int(m_val) or m_val not in (0, 1):
                raise ValueError("Giá trị mask phải là int 0 hoặc 1 (không nhận bool).")

    if not per_token:
        return 0.0

    if loss_type == "grpo":
        comp_losses: list[float] = []
        for tok_row, mask_row in zip(per_token, mask):
            kept = [float(t) for t, m_val in zip(tok_row, mask_row) if m_val == 1]
            comp_losses.append(sum(kept) / len(kept) if kept else 0.0)
        res = sum(comp_losses) / len(per_token)
        return 0.0 if res == 0.0 else float(res)

    kept_tokens = [
        float(t)
        for tok_row, mask_row in zip(per_token, mask)
        for t, m_val in zip(tok_row, mask_row)
        if m_val == 1
    ]
    if not kept_tokens:
        return 0.0
    res = sum(kept_tokens) / len(kept_tokens)
    return 0.0 if res == 0.0 else float(res)
