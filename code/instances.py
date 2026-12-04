"""Bipartite matching bandit instance generators.

Each generator returns (mu, mask) with diagonal optimum.
mu  : n x n matrix of mean rewards
mask: boolean n x n; True = edge present (for sparse graphs).
For dense K_{n,n}, mask is None or all True.
"""

import numpy as np


def single_cycle_instance(n=4, gap=0.6, baseline=0.5, far=-1.0):
    """Diagonal optimum; one short binding cycle on rows (0, 1).
    The 4-cycle (0,0)(0,1)(1,1)(1,0) has gap = baseline - (baseline - gap/2)
    times 2 = gap. All other off-diagonal entries = far (large negative,
    so no other cycle is competitive).
    """
    mu = np.full((n, n), far, dtype=float)
    for i in range(n):
        mu[i, i] = baseline
    mu[0, 1] = baseline - gap / 2
    mu[1, 0] = baseline - gap / 2
    return mu, None


def long_cycle_instance(n=6, cycle_len=6, gap=0.8, baseline=1.0, far=-2.0):
    """Diagonal optimum; one long binding cycle of length 2*cycle_len/2 = cycle_len
    (uses cycle_len rows). Edges (r, r+1 mod cycle_len) for r=0..cycle_len-1 have
    mean baseline - gap / cycle_len, so the cycle gap is exactly `gap`.
    Other rows (cycle_len..n-1) keep diagonal optimum trivially.
    """
    assert cycle_len <= n
    mu = np.full((n, n), far, dtype=float)
    for i in range(n):
        mu[i, i] = baseline
    cycle_share = gap / cycle_len
    for r in range(cycle_len):
        i = r
        j = (r + 1) % cycle_len
        mu[i, j] = baseline - cycle_share
    return mu, None


def multi_cycle_disjoint_instance(n=4, cycle_gap=0.6, baseline=0.5, far=-1.0):
    """Two disjoint 4-cycles each with the same gap. The multi-cycle competitor
    that flips both has action gap 2*cycle_gap.
    """
    assert n >= 4
    mu = np.full((n, n), far, dtype=float)
    for i in range(n):
        mu[i, i] = baseline
    mu[0, 1] = baseline - cycle_gap / 2
    mu[1, 0] = baseline - cycle_gap / 2
    mu[2, 3] = baseline - cycle_gap / 2
    mu[3, 2] = baseline - cycle_gap / 2
    return mu, None


def multi_cycle_trap_instance(n=6, gap_short=0.5, gap_long=2.0,
                              baseline=1.0, far=-2.5):
    """Multi-cycle trap: a single short cycle is the binding alternative, but
    a multi-cycle competitor (short + long) has much larger action gap.
    Cycle C_short: (0,1)(1,0), gap = gap_short.
    Cycle C_long : (2,3)(3,4)(4,5)(5,2), gap = gap_long.
    Both disjoint. Multi-cycle competitor flips both, action gap gap_short+gap_long.
    Binding statistical alternative is C_short (with the smaller gap and few edges).
    """
    assert n >= 6
    mu = np.full((n, n), far, dtype=float)
    for i in range(n):
        mu[i, i] = baseline
    mu[0, 1] = baseline - gap_short / 2
    mu[1, 0] = baseline - gap_short / 2
    long_share = gap_long / 4
    mu[2, 3] = baseline - long_share
    mu[3, 4] = baseline - long_share
    mu[4, 5] = baseline - long_share
    mu[5, 2] = baseline - long_share
    return mu, None


def irrelevant_uncertain_edges_instance(n=4, cycle_gap=0.6, baseline=0.5,
                                         far=-2.0, seed=42):
    """Diagonal optimum with one binding short cycle, but many off-diagonal
    edges have high-variance/high-spread means at very negative values.
    An algorithm that balances edge counts uniformly wastes samples on these
    irrelevant edges.
    """
    rng = np.random.default_rng(seed)
    mu = np.full((n, n), far, dtype=float)
    for i in range(n):
        for j in range(n):
            if i != j:
                mu[i, j] = far + rng.uniform(-1.0, 1.0)
    for i in range(n):
        mu[i, i] = baseline
    mu[0, 1] = baseline - cycle_gap / 2
    mu[1, 0] = baseline - cycle_gap / 2
    return mu, None


def sparse_bipartite_instance(n=8, p=0.5, gap=0.6, baseline=0.5,
                              far=-1.5, seed=0):
    """Sparse bipartite graph with a planted perfect matching (diagonal).
    Each non-diagonal edge appears with probability p (independently).
    Planted binding short cycle on rows (0, 1): edges (0,1) and (1,0) are
    forced present with means baseline - gap/2.
    Returns (mu, mask). mu has `far` on non-edges (essentially ignored by
    correctly-restricted algorithms); mask marks allowed edges.
    """
    rng = np.random.default_rng(seed)
    mask = np.zeros((n, n), dtype=bool)
    for i in range(n):
        mask[i, i] = True
    for i in range(n):
        for j in range(n):
            if i != j and rng.random() < p:
                mask[i, j] = True
    # Force planted cycle present.
    mask[0, 1] = True
    mask[1, 0] = True
    mu = np.full((n, n), far, dtype=float)
    for i in range(n):
        mu[i, i] = baseline
    for i in range(n):
        for j in range(n):
            if mask[i, j] and i != j:
                mu[i, j] = baseline - 2.0  # off-edges in cycle are bad
    mu[0, 1] = baseline - gap / 2
    mu[1, 0] = baseline - gap / 2
    return mu, mask


def random_dense_instance(n=4, scale=0.6, seed=0):
    """Random dense K_{n,n} instance: diagonal = baseline; off-diagonal
    drawn so the diagonal is the unique optimum with random binding cycles.
    Used for the T*_action vs T*_cyc empirical equality figure.
    """
    rng = np.random.default_rng(seed)
    mu = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                mu[i, j] = 1.0
            else:
                mu[i, j] = rng.uniform(0.0, 1.0 - scale)
    return mu, None
