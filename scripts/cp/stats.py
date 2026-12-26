"""Small statistics helpers without scipy: Wilson interval, two-sided Fisher exact test, exact McNemar.

Usage as a script: python scripts/cp/stats.py a/n b/m [c/k ...]   (Wilson CI of each, Fisher test of each pair vs the first)
"""

from __future__ import annotations

import math
import sys


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def fisher_exact(a: int, n: int, b: int, m: int) -> float:
    """Two-sided Fisher exact p for successes a/n vs b/m (sum of tables at most as likely as observed)."""
    k, total = a + b, n + m
    denom = math.comb(total, k)

    def prob(x: int) -> float:
        return math.comb(n, x) * math.comb(m, k - x) / denom

    p_obs = prob(a)
    lo, hi = max(0, k - m), min(k, n)
    return min(1.0, sum(prob(x) for x in range(lo, hi + 1) if prob(x) <= p_obs * (1 + 1e-9)))


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p from the discordant counts b (A only) and c (B only)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def main() -> None:
    pairs = [tuple(map(int, s.split("/"))) for s in sys.argv[1:]]
    for i, (k, n) in enumerate(pairs):
        lo, hi = wilson(k, n)
        line = f"{k}/{n} = {k / n:6.1%}  [{lo:6.1%}, {hi:6.1%}]"
        if i:
            line += f"  vs first: Fisher p = {fisher_exact(pairs[0][0], pairs[0][1], k, n):.3g}"
        print(line)


if __name__ == "__main__":
    main()
