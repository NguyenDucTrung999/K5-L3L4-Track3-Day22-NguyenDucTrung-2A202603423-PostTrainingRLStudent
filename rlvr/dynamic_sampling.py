"""Online Dynamic Sampling of DAPO as a pure-Python batch planner.

`gpu/dynamic_sampling.py` gọi đúng lớp này bên trong GRPOTrainer: mỗi vòng sinh, trainer đưa
reward từng nhóm vào `offer`, hỏi `done` để biết có cần sinh thêm prompt mới không, rồi lấy
`take` để ghép batch huấn luyện. Lớp không biết gì về tensor hay model, nên chấm được trên CPU.
"""

import math


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def is_signal_group(rewards: list[float], tol: float = 1e-6) -> bool:
    """Trả True nếu nhóm có tín hiệu học (signal group), xem slide 57 và 62."""
    if not isinstance(rewards, list) or len(rewards) < 2 or any(not _is_real(r) for r in rewards):
        raise ValueError("rewards phải là list ít nhất 2 số thực hữu hạn (không nhận bool).")
    if not _is_real(tol) or tol < 0.0:
        raise ValueError("tol phải là số thực hữu hạn không âm.")
    return (max(rewards) - min(rewards)) > tol


class DynamicSampler:
    """Gom nhóm có tín hiệu cho đến khi đủ `need` nhóm hoặc hết `max_rounds` vòng sinh."""

    def __init__(self, need: int, max_rounds: int = 3, tol: float = 1e-6):
        if not _is_int(need) or need < 1:
            raise ValueError("need phải là int dương (không nhận bool).")
        if not _is_int(max_rounds) or max_rounds < 1:
            raise ValueError("max_rounds phải là int dương (không nhận bool).")
        if not _is_real(tol) or tol < 0.0:
            raise ValueError("tol phải là số hữu hạn không âm.")
        self.need = need
        self.max_rounds = max_rounds
        self.tol = float(tol)
        self.rounds = 0
        self.groups_generated = 0
        self._kept: list[int] = []
        self._spare: list[int] = []

    def offer(self, group_rewards: list[list[float]]) -> list[int]:
        """Nhận reward của các nhóm trong một vòng, trả chỉ số toàn cục của nhóm được giữ."""
        if self.done():
            raise RuntimeError("Không thể gọi offer() sau khi done() đã True.")
        if not isinstance(group_rewards, list):
            raise ValueError("group_rewards phải là list các nhóm reward.")
        signals = [is_signal_group(group, self.tol) for group in group_rewards]

        kept_round: list[int] = []
        for offset, has_signal in enumerate(signals):
            global_idx = self.groups_generated + offset
            if has_signal:
                if len(self._kept) < self.need:
                    self._kept.append(global_idx)
                    kept_round.append(global_idx)
            else:
                self._spare.append(global_idx)

        self.rounds += 1
        self.groups_generated += len(group_rewards)
        return kept_round

    def done(self) -> bool:
        """True khi đã giữ đủ need nhóm có tín hiệu hoặc đã dùng hết max_rounds vòng."""
        return len(self._kept) >= self.need or self.rounds >= self.max_rounds

    def missing(self) -> int:
        """Số nhóm có tín hiệu còn thiếu để đủ need (không âm)."""
        return max(0, self.need - len(self._kept))

    def take(self) -> dict:
        """Trả kế hoạch ghép batch, chỉ gọi được khi done() là True (nếu không: RuntimeError)."""
        if not self.done():
            raise RuntimeError("Chỉ gọi được take() khi done() là True.")
        shortfall = max(0, self.need - len(self._kept))
        filled = list(self._spare[:shortfall])
        return {
            "kept": list(self._kept),
            "filled": filled,
            "rounds": self.rounds,
            "groups_generated": self.groups_generated,
            "need": self.need,
            "signal_rate": len(self._kept) / self.need,
        }
