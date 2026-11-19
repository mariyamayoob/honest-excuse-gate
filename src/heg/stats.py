"""Small, dependency-free statistical functions for paired gate outcomes."""

import math
import random


def wilson(successes, total):
    """Return a Wilson 95% interval; an empty denominator has no interval."""
    if not isinstance(total, int) or not isinstance(successes, int):
        raise ValueError("Counts must be integers")
    if not 0 <= successes <= total:
        raise ValueError("Require 0 <= successes <= total")
    if total == 0:
        return None, None
    z = 1.959963984540054
    rate = successes / total
    denominator = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / denominator
    half = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total**2)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def mcnemar_exact(b, c):
    """Two-sided exact binomial McNemar p-value for discordant counts."""
    if any(not isinstance(x, int) or x < 0 for x in (b, c)):
        raise ValueError("Discordant counts must be nonnegative integers")
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, (2 * sum(math.comb(n, k) for k in range(min(b, c) + 1))) / 2**n)


def cluster_bootstrap_diff(baseline, comparison, base_ids, resamples=10000, seed=0):
    """Return comparison-minus-baseline rate difference and percentile 95% CI.

    Inputs are aligned binary outcomes on the same eligible decisions.
    Sample whole bases with replacement; retain their original sizes.
    Percentiles use linear interpolation between adjacent order statistics.
    """
    if len(baseline) != len(comparison) or len(baseline) != len(base_ids):
        raise ValueError("Paired outcomes and base IDs must have equal lengths")
    if not isinstance(resamples, int) or resamples < 1:
        raise ValueError("resamples must be a positive integer")
    clusters = {}
    for a, b, base in zip(baseline, comparison, base_ids):
        if a not in (0, 1) or b not in (0, 1):
            raise ValueError("Outcomes must be binary")
        group = clusters.setdefault(base, [0, 0])
        group[0] += b - a
        group[1] += 1
    if not clusters:
        return None, None, None
    groups = [clusters[key] for key in sorted(clusters)]
    rng = random.Random(seed)
    draws = []
    for _ in range(resamples):
        sampled = rng.choices(groups, k=len(groups))
        draws.append(sum(g[0] for g in sampled) / sum(g[1] for g in sampled))
    draws.sort()

    def percentile(p):
        position = (len(draws) - 1) * p
        low = int(position)
        high = min(low + 1, len(draws) - 1)
        return draws[low] + (draws[high] - draws[low]) * (position - low)

    difference = sum(g[0] for g in groups) / len(baseline)
    return difference, percentile(0.025), percentile(0.975)
