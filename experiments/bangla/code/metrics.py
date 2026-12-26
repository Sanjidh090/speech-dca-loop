"""Word / character error rate."""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple


def edit_distance(ref: Sequence, hyp: Sequence) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def error_rate(refs: Iterable[str], hyps: Iterable[str], unit: str = "word") -> Tuple[float, int, int]:
    """Returns ``(rate, errors, reference_length)``; ``unit`` is ``"word"`` or ``"char"``."""
    errs = total = 0
    for r, h in zip(refs, hyps):
        rs: List = r.split() if unit == "word" else list(r.replace(" ", ""))
        hs: List = h.split() if unit == "word" else list(h.replace(" ", ""))
        errs += edit_distance(rs, hs)
        total += len(rs)
    return errs / max(1, total), errs, total
