"""Game-value oracles for matching pure exploration.

Provides:
  - enumerate_directed_cycles(n)           — canonical M*-alternating cycles
  - enumerate_directed_cycles_on(n, edges) — restricted to allowed arcs (sparse)
  - enumerate_matchings(n)                 — all perfect matchings of K_{n,n}
  - cycle_phi(q, mu, cycle)
  - action_phi(q, mu, M, Mstar)
  - solve_cycle_game(mu, cycles, ...)      — projected gradient for T*_cyc
  - solve_action_game(mu, matchings, ...)  — projected gradient for T*_action
  - compute_Tstar_cyc(mu, cycles)
  - compute_Tstar_action(mu, matchings)
  - project_doubly_stochastic / project_to_polytope(mask)
"""

import numpy as np
from itertools import combinations, permutations
from scipy import sparse


# -----------------------------------------------------------------------------
# Enumeration
# -----------------------------------------------------------------------------

def enumerate_directed_cycles(n):
    """All simple directed cycles on n vertices (no self-loops), canonical form
    (smallest vertex first). After relabelling so M^* is the diagonal of K_{n,n},
    these are in bijection with M^*-alternating cycles."""
    cycles = []
    for k in range(2, n + 1):
        for subset in combinations(range(n), k):
            base = subset[0]
            for perm in permutations(subset[1:]):
                cycles.append((base,) + perm)
    return cycles


def enumerate_directed_cycles_on(n, allowed_arcs):
    """Simple directed cycles on n vertices restricted to arcs in `allowed_arcs`,
    enumerated by DFS from each vertex (canonical form: smallest vertex first).
    Much faster than brute combinatorial enumeration when graph is sparse.
    """
    out_adj = [[] for _ in range(n)]
    for (i, j) in allowed_arcs:
        out_adj[i].append(j)
    for v in range(n):
        out_adj[v].sort()
    cycles = []

    def dfs(start, current, path, in_path):
        for nxt in out_adj[current]:
            if nxt < start:
                continue  # canonical form: start is smallest vertex
            if nxt == start and len(path) >= 2:
                cycles.append(tuple(path))
            elif not in_path[nxt]:
                in_path[nxt] = True
                path.append(nxt)
                dfs(start, nxt, path, in_path)
                path.pop()
                in_path[nxt] = False

    for start in range(n):
        in_path = [False] * n
        in_path[start] = True
        dfs(start, start, [start], in_path)
    return cycles


def enumerate_matchings(n):
    """All n! perfect matchings of K_{n,n}, each as a tuple sigma where
    sigma[i] = j means edge (i, j) is in the matching. Excludes the identity."""
    return [perm for perm in permutations(range(n))]


def cycle_edges(cycle):
    """For a directed cycle (v_0, v_1, ..., v_{k-1}) and diagonal reference
    matching, return (diag_edges, off_edges).
    diag : the k matched edges (v_r, v_r) being removed by the flip.
    off  : the k unmatched edges (v_r, v_{r+1 mod k}) being added by the flip.
    """
    k = len(cycle)
    diag = [(cycle[r], cycle[r]) for r in range(k)]
    off = [(cycle[r], cycle[(r + 1) % k]) for r in range(k)]
    return diag, off


# -----------------------------------------------------------------------------
# Per-competitor information rate
# -----------------------------------------------------------------------------

def cycle_phi(q, mu, cycle, eps=1e-12):
    """phi_C(q, mu) = Delta_C^2 / (2 * V_C(q)) with Delta_C, V_C wrt diagonal."""
    diag, off = cycle_edges(cycle)
    delta = sum(mu[i, j] for i, j in diag) - sum(mu[i, j] for i, j in off)
    if delta <= 0:
        return 0.0
    var = sum(1.0 / max(q[i, j], eps) for i, j in diag) \
        + sum(1.0 / max(q[i, j], eps) for i, j in off)
    return float(delta ** 2 / (2.0 * var))


def action_phi(q, mu, M, Mstar=None, eps=1e-12):
    """phi_M(q, mu) = Delta(M)^2 / (2 * V_M(q)) for a competing matching M,
    where Delta(M) = mu(M*) - mu(M) and V_M = sum 1/q_e over e in M Δ M*.
    If Mstar=None, diagonal is used as M*.
    """
    n = len(M)
    if Mstar is None:
        Mstar = tuple(range(n))
    delta = sum(mu[i, Mstar[i]] - mu[i, M[i]] for i in range(n))
    if delta <= 0:
        return 0.0
    var = 0.0
    for i in range(n):
        if Mstar[i] != M[i]:
            var += 1.0 / max(q[i, Mstar[i]], eps)
            var += 1.0 / max(q[i, M[i]], eps)
    return float(delta ** 2 / (2.0 * var))


# -----------------------------------------------------------------------------
# Polytope projection
# -----------------------------------------------------------------------------

def project_doubly_stochastic(q, n_iter=80, eps=1e-12):
    """Sinkhorn projection onto K_{n,n} doubly stochastic polytope."""
    q = np.maximum(q, eps)
    for _ in range(n_iter):
        q = q / q.sum(axis=1, keepdims=True)
        q = q / q.sum(axis=0, keepdims=True)
    return q


def project_to_polytope(q, mask, n_iter=120, eps=1e-12):
    """Sinkhorn projection onto bipartite matching polytope of graph with
    allowed edges given by mask (boolean n x n, True = edge present).
    Returns a q with q[i,j]=0 outside mask and row/col sums 1.
    """
    q = np.where(mask, np.maximum(q, eps), 0.0)
    for _ in range(n_iter):
        rs = q.sum(axis=1, keepdims=True)
        rs = np.maximum(rs, eps)
        q = q / rs
        q = np.where(mask, q, 0.0)
        cs = q.sum(axis=0, keepdims=True)
        cs = np.maximum(cs, eps)
        q = q / cs
        q = np.where(mask, q, 0.0)
    return q


# -----------------------------------------------------------------------------
# Game solvers
# -----------------------------------------------------------------------------

def _worst_cycle(q, mu, cycles, eps=1e-12):
    best = None
    best_phi = float("inf")
    best_var = 1.0
    best_delta = 0.0
    for cyc in cycles:
        diag, off = cycle_edges(cyc)
        delta = sum(mu[i, j] for i, j in diag) - sum(mu[i, j] for i, j in off)
        if delta <= 0:
            continue
        var = sum(1.0 / max(q[i, j], eps) for i, j in diag) \
            + sum(1.0 / max(q[i, j], eps) for i, j in off)
        phi = delta ** 2 / (2.0 * var)
        if phi < best_phi:
            best_phi = phi
            best = cyc
            best_var = var
            best_delta = delta
    return best, best_delta, best_var, best_phi


def build_cycle_incidence(cycles, n):
    """Signed and unsigned sparse cycle-edge incidence (|C| x n^2), flat index
    i*n+j. Signed: +1 on diagonal(reference) edges, -1 on off edges. Unsigned:
    1 on every cycle edge. Precompute once per (fixed) cycle set for a vectorized
    worst-cycle search."""
    rs, cs, vs, ra, ca = [], [], [], [], []
    for k, cyc in enumerate(cycles):
        diag, off = cycle_edges(cyc)
        for (i, j) in diag:
            rs.append(k); cs.append(i * n + j); vs.append(1.0)
            ra.append(k); ca.append(i * n + j)
        for (i, j) in off:
            rs.append(k); cs.append(i * n + j); vs.append(-1.0)
            ra.append(k); ca.append(i * n + j)
    m = n * n
    K = max(len(cycles), 1)
    S = sparse.csr_matrix((vs, (rs, cs)), shape=(K, m))
    A = sparse.csr_matrix((np.ones(len(ra)), (ra, ca)), shape=(K, m))
    return S, A


def solve_cycle_game_vec(mu, cycles, S, A, mask=None, n_iter=600, lr=0.04,
                         tol=1e-6, patience=25):
    """Vectorized projected-subgradient ascent on min_C phi_C(q).

    Mathematically identical to solve_cycle_game (same worst-cycle subgradient,
    same Sinkhorn projection) but the worst-cycle search is a single sparse
    matrix-vector product instead of a Python loop over cycles. Adds a relative
    convergence test so iterations can be raised safely. Returns q.
    """
    n = mu.shape[0]
    if mask is None:
        mask = np.ones((n, n), dtype=bool)
    q = project_to_polytope(mask.astype(float), mask)
    muf = mu.reshape(-1)
    deltas = S.dot(muf)                       # |C|
    dpos2 = np.maximum(deltas, 0.0) ** 2
    active = deltas > 0
    if not active.any():
        return q
    indptr, indices = A.indptr, A.indices      # csr row slices, no tolil
    best_val = -np.inf
    best_q = q.copy()
    no_improve = 0
    for it in range(n_iter):
        invq = (1.0 / np.maximum(q, 1e-12)).reshape(-1)
        V = A.dot(invq)                        # |C|
        phi = np.where(active, dpos2 / (2.0 * np.maximum(V, 1e-12)), np.inf)
        k = int(np.argmin(phi))
        val = phi[k]                            # min_C phi_C(q): game maximizes this
        if val > best_val * (1.0 + tol):
            best_val = val
            best_q = q.copy()
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break
        coef = deltas[k] ** 2 / (2.0 * V[k] ** 2)
        qflat = q.reshape(-1).copy()
        idx = indices[indptr[k]:indptr[k + 1]]
        g = coef / np.maximum(qflat[idx] ** 2, 1e-24)
        gmax = max(g.max(), 1e-12)
        step = lr / (1.0 + 0.001 * it)
        qflat[idx] = qflat[idx] + step * g / gmax
        q = qflat.reshape(n, n)
        q = project_to_polytope(np.where(mask, np.maximum(q, 1e-10), 0.0), mask)
    return best_q


def solve_cycle_game(mu, cycles, mask=None, n_iter=400, lr=0.04, verbose=False):
    """Projected (sub)gradient ascent on q in P(G) of min_C phi_C(q, mu).
    mu : n x n means, diagonal-optimal (caller relabels if needed).
    cycles : list of canonical cycles to consider.
    mask : optional boolean n x n; if None, full K_{n,n}.
    Returns q.
    """
    n = mu.shape[0]
    if mask is None:
        mask = np.ones((n, n), dtype=bool)
    # uniform start on support
    q = mask.astype(float)
    q = project_to_polytope(q, mask)
    history = []
    for it in range(n_iter):
        cyc, delta, var, phi = _worst_cycle(q, mu, cycles)
        if cyc is None or delta <= 0:
            break
        # subgradient of phi_C(q) w.r.t. q_e for e in C:
        # phi = delta^2 / (2 V), grad_q phi = (delta^2 / 2) * (1/V^2) * (1/q_e^2)
        # since dV/dq_e = -1/q_e^2.
        grad = np.zeros((n, n))
        diag, off = cycle_edges(cyc)
        coef = delta ** 2 / (2.0 * var ** 2)
        for (i, j) in diag + off:
            grad[i, j] = coef / max(q[i, j] ** 2, 1e-24)
        gmax = max(np.max(grad), 1e-12)
        step = lr / (1.0 + 0.001 * it)
        q = q + step * grad / gmax
        q = project_to_polytope(np.where(mask, np.maximum(q, 1e-10), 0.0), mask)
        if verbose and (it % 50 == 0):
            history.append(phi)
    return q


def solve_cycle_game_fw(mu, cycles, mask=None, n_iter=400, eps=1e-12):
    """Projection-free Frank-Wolfe ascent on the cycle game.

    This uses the same worst-cycle subgradient as solve_cycle_game, but each
    update calls a max-weight matching oracle instead of projecting back to the
    matching polytope. It is intended as an oracle-efficient FW-style baseline.
    """
    from scipy.optimize import linear_sum_assignment

    n = mu.shape[0]
    if mask is None:
        mask = np.ones((n, n), dtype=bool)
    q = project_to_polytope(mask.astype(float), mask)
    for it in range(n_iter):
        cyc, delta, var, _ = _worst_cycle(q, mu, cycles)
        if cyc is None or delta <= 0:
            break
        grad = np.zeros((n, n))
        diag, off = cycle_edges(cyc)
        coef = delta ** 2 / (2.0 * var ** 2)
        for (i, j) in diag + off:
            grad[i, j] = coef / max(q[i, j] ** 2, eps ** 2)
        scores = np.where(mask, grad, -1e9)
        _, col = linear_sum_assignment(-scores)
        s = np.zeros_like(q)
        for i, j in enumerate(col):
            if mask[i, j]:
                s[i, j] = 1.0
        gamma = 2.0 / (it + 2.0)
        q = (1.0 - gamma) * q + gamma * s
        q = np.where(mask, np.maximum(q, eps), 0.0)
        # Very small numerical renormalization; FW iterates are already convex
        # combinations of feasible matchings.
        q = project_to_polytope(q, mask, n_iter=8, eps=eps)
    return q


def _worst_action(q, mu, matchings, Mstar=None, eps=1e-12):
    n = mu.shape[0]
    if Mstar is None:
        Mstar = tuple(range(n))
    best = None
    best_phi = float("inf")
    best_var = 1.0
    best_delta = 0.0
    for M in matchings:
        if tuple(M) == tuple(Mstar):
            continue
        delta = sum(mu[i, Mstar[i]] - mu[i, M[i]] for i in range(n))
        if delta <= 0:
            continue
        var = 0.0
        for i in range(n):
            if Mstar[i] != M[i]:
                var += 1.0 / max(q[i, Mstar[i]], eps)
                var += 1.0 / max(q[i, M[i]], eps)
        phi = delta ** 2 / (2.0 * var)
        if phi < best_phi:
            best_phi = phi
            best = M
            best_var = var
            best_delta = delta
    return best, best_delta, best_var, best_phi


def solve_action_game(mu, matchings, mask=None, Mstar=None, n_iter=400, lr=0.04):
    """Projected (sub)gradient ascent for sup_q min_M Δ(M)^2/(2 V_M(q)).
    Diagonal optimum assumed unless Mstar given.
    """
    n = mu.shape[0]
    if mask is None:
        mask = np.ones((n, n), dtype=bool)
    if Mstar is None:
        Mstar = tuple(range(n))
    q = mask.astype(float)
    q = project_to_polytope(q, mask)
    for it in range(n_iter):
        M, delta, var, phi = _worst_action(q, mu, matchings, Mstar)
        if M is None or delta <= 0:
            break
        grad = np.zeros((n, n))
        coef = delta ** 2 / (2.0 * var ** 2)
        for i in range(n):
            if Mstar[i] != M[i]:
                grad[i, Mstar[i]] = coef / max(q[i, Mstar[i]] ** 2, 1e-24)
                grad[i, M[i]] += coef / max(q[i, M[i]] ** 2, 1e-24)
        gmax = max(np.max(grad), 1e-12)
        step = lr / (1.0 + 0.001 * it)
        q = q + step * grad / gmax
        q = project_to_polytope(np.where(mask, np.maximum(q, 1e-10), 0.0), mask)
    return q


# -----------------------------------------------------------------------------
# Characteristic times
# -----------------------------------------------------------------------------

def compute_Tstar_cyc(mu, cycles=None, mask=None, n_iter=400, refine=True):
    """T*_cyc(mu) = 1 / sup_q min_C phi_C(q, mu).
    Diagonal optimum assumed. If cycles is None, full K_{n,n} enumeration."""
    n = mu.shape[0]
    if cycles is None:
        cycles = enumerate_directed_cycles(n)
    q = solve_cycle_game(mu, cycles, mask=mask, n_iter=n_iter)
    if refine:
        q = solve_cycle_game(mu, cycles, mask=mask, n_iter=n_iter, lr=0.01)
    phi_min = float("inf")
    for cyc in cycles:
        phi = cycle_phi(q, mu, cyc)
        if 0 < phi < phi_min:
            phi_min = phi
    if phi_min == float("inf") or phi_min <= 0:
        return float("inf"), q
    return 1.0 / phi_min, q


def compute_Tstar_action(mu, matchings=None, mask=None, n_iter=400, refine=True, Mstar=None):
    """T*_action(mu) = 1 / sup_q min_M phi_M(q, mu).
    Diagonal optimum assumed unless Mstar given. If matchings is None, all perms.
    Use only for small n (n <= 7 in practice)."""
    n = mu.shape[0]
    if Mstar is None:
        Mstar = tuple(range(n))
    if matchings is None:
        matchings = enumerate_matchings(n)
    q = solve_action_game(mu, matchings, mask=mask, Mstar=Mstar, n_iter=n_iter)
    if refine:
        q = solve_action_game(mu, matchings, mask=mask, Mstar=Mstar, n_iter=n_iter, lr=0.01)
    phi_min = float("inf")
    for M in matchings:
        if tuple(M) == tuple(Mstar):
            continue
        phi = action_phi(q, mu, M, Mstar=Mstar)
        if 0 < phi < phi_min:
            phi_min = phi
    if phi_min == float("inf") or phi_min <= 0:
        return float("inf"), q
    return 1.0 / phi_min, q
