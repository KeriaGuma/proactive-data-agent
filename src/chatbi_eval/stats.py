"""Two-sided Exact McNemar test and paired Bootstrap 95% confidence intervals."""
from __future__ import annotations

import math
import random


def exact_mcnemar_pvalue(b: int, c: int) -> float:
    """Exact two-sided binomial p-value on discordant pairs (b: arm A only, c: arm B only)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci(
    outcomes_a: list[bool],
    outcomes_b: list[bool],
    *,
    n_boot: int = 4000,
    seed: int = 42,
) -> dict:
    """Compute paired accuracy difference (B - A) in percentage points and 95% bootstrap CI."""
    if len(outcomes_a) != len(outcomes_b) or not outcomes_a:
        raise ValueError("Paired outcomes must be non-empty and equal length")
    n = len(outcomes_a)
    diffs = [(1.0 if b else 0.0) - (1.0 if a else 0.0) for a, b in zip(outcomes_a, outcomes_b)]
    mean_diff = sum(diffs) / n
    b_only = sum(1 for a, b in zip(outcomes_a, outcomes_b) if b and not a)
    a_only = sum(1 for a, b in zip(outcomes_a, outcomes_b) if a and not b)

    rng = random.Random(seed)
    samples = []
    for _ in range(n_boot):
        draw = [diffs[rng.randrange(n)] for _ in range(n)]
        samples.append(sum(draw) / n)
    samples.sort()
    lo = samples[int(0.025 * n_boot)]
    hi = samples[int(0.975 * n_boot) - 1]
    return {
        "n_pairs": n,
        "acc_a": round(sum(outcomes_a) / n, 4),
        "acc_b": round(sum(outcomes_b) / n, 4),
        "diff_pp": round(mean_diff * 100, 2),
        "discordant_a_only": a_only,
        "discordant_b_only": b_only,
        "exact_mcnemar_p": round(exact_mcnemar_pvalue(a_only, b_only), 5),
        "ci95_pp": [round(lo * 100, 2), round(hi * 100, 2)],
    }
