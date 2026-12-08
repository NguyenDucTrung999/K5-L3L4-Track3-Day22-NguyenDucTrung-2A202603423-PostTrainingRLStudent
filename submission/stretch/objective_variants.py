"""Bonus S4: Biến thể objective RLVR (Dr. GRPO và Sequence-Level Importance Sampling)."""

import math


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Tính advantage không chuẩn hóa độ lệch chuẩn theo Dr. GRPO (Liu et al., 2025).

     Lý do thiết kế:
    - Trong GRPO gốc, chia cho `std_g + eps` làm phóng đại gradient ở các câu quá dễ hoặc
      quá khó (nơi chỉ 1/G mẫu khác biệt khiến std nhỏ), gây thiên lệch độ khó (difficulty bias).
    - Dr. GRPO chỉ trừ trung bình nhóm: A_i = R_i - mean(R_group).

    Ví dụ tính tay:
    - rewards = [1.0, 0.0, 0.0, 1.0], G = 4 -> mean = 0.5 -> A = [0.5, -0.5, -0.5, 0.5].
    - rewards = [1.0, 0.0, 0.0, 0.0], G = 4 -> mean = 0.25 -> A = [0.75, -0.25, -0.25, -0.25].
    """
    if not isinstance(rewards, list) or any(not _is_real(r) for r in rewards):
        raise ValueError("rewards phải là list các số thực hữu hạn.")
    if not _is_int(G) or G < 1 or len(rewards) % G != 0:
        raise ValueError("G phải là int dương và chia hết độ dài rewards.")
    if not rewards:
        return []

    advantages: list[float] = []
    for g in range(len(rewards) // G):
        group = [float(x) for x in rewards[g * G : (g + 1) * G]]
        mean_g = group[0] if len(set(group)) == 1 else sum(group) / G
        advantages.extend(0.0 if val == mean_g else float(val - mean_g) for val in group)
    return advantages


def dr_grpo_aggregate_loss(per_token: list[list[float]], mask: list[list[int]],
                           max_len: int = 128) -> float:
    """Gộp loss không thiên lệch độ dài theo Dr. GRPO: chia cho hằng số B * max_len.

    Lý do thiết kế:
    - GRPO chia mỗi chuỗi cho độ dài riêng |o_i|, khiến mô hình kéo dài câu trả lời sai
      (để pha loãng phạt âm trên mỗi token) và rút ngắn câu đúng (length bias).
    - DAPO chia cho tổng số token thực tế sum_i |o_i|, phụ thuộc độ dài trung bình của batch.
    - Dr. GRPO chuẩn hóa mỗi completion bằng cùng hằng số cố định `max_len` rồi lấy trung bình
      trên B completion: L = (1 / (B * max_len)) * sum_{i=1}^B sum_{t : mask_{i,t}=1} l_{i,t}.

    Ví dụ tính tay:
    - Batch B = 2 completion, max_len = 4:
      per_token = [[-1.0], [1.0, 1.0, 1.0, 5.0]], mask = [[1], [1, 1, 1, 0]].
      Tổng token loss hợp lệ = (-1.0) + (1.0 + 1.0 + 1.0) = 2.0.
      Mẫu số cố định = B * max_len = 2 * 4 = 8.
      Dr. GRPO loss = 2.0 / 8 = 0.25 (so với GRPO = 0.0 và DAPO = 2.0 / 4 = 0.5).
    """
    if not _is_int(max_len) or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là hai list cùng số hàng.")

    total_loss = 0.0
    for tok_row, mask_row in zip(per_token, mask):
        if not isinstance(tok_row, list) or not isinstance(mask_row, list) or len(tok_row) != len(mask_row):
            raise ValueError("Mỗi hàng của per_token và mask phải cùng độ dài.")
        if len(tok_row) > max_len:
            raise ValueError("Độ dài hàng vượt quá max_len.")
        for tok, m_val in zip(tok_row, mask_row):
            if not _is_real(tok) or not _is_int(m_val) or m_val not in (0, 1):
                raise ValueError("Dữ liệu token loss hoặc mask không hợp lệ.")
            if m_val == 1:
                total_loss += float(tok)

    if not per_token:
        return 0.0
    res = total_loss / (len(per_token) * max_len)
    return 0.0 if res == 0.0 else float(res)


def sequence_importance_loss(token_log_ratios: list[float], mask: list[int], adv: float,
                             eps_low: float = 0.2, eps_high: float | None = None) -> float:
    """Sequence-level geometric importance sampling (kiểu GSPO) cho một completion.

    Định nghĩa:
    - Với các token hợp lệ (mask = 1), trung bình log-ratio mức chuỗi là:
      u(y) = (1 / |y|) * sum_{t: mask_t=1} log(pi_theta(y_t) / pi_old(y_t)).
    - Tỷ số quan trọng trung bình hình học: s(y) = exp(u(y)).
    - Clip ở mức chuỗi vào [1 - eps_low, 1 + eps_high]:
      L_seq = -min(s(y) * adv, clip(s(y), 1 - eps_low, 1 + eps_high) * adv).
    - Nếu không có token nào hợp lệ (|y| = 0) -> trả 0.0.
    """
    if not isinstance(token_log_ratios, list) or not isinstance(mask, list):
        raise ValueError("token_log_ratios và mask phải là list.")
    if len(token_log_ratios) != len(mask):
        raise ValueError("token_log_ratios và mask phải có cùng độ dài.")
    if not _is_real(adv) or not _is_real(eps_low) or eps_low < 0.0:
        raise ValueError("adv hoặc eps_low không hợp lệ.")
    high = float(eps_low) if eps_high is None else float(eps_high)
    if not _is_real(high) or high < 0.0:
        raise ValueError("eps_high không hợp lệ.")

    kept_logs: list[float] = []
    for log_r, m_val in zip(token_log_ratios, mask):
        if not _is_real(log_r) or not _is_int(m_val) or m_val not in (0, 1):
            raise ValueError("Giá trị log-ratio hoặc mask không hợp lệ.")
        if m_val == 1:
            kept_logs.append(float(log_r))

    if not kept_logs:
        return 0.0
    seq_ratio = math.exp(sum(kept_logs) / len(kept_logs))
    clipped = min(max(seq_ratio, 1.0 - float(eps_low)), 1.0 + high)
    loss = -min(seq_ratio * float(adv), clipped * float(adv))
    return 0.0 if loss == 0.0 else float(loss)
