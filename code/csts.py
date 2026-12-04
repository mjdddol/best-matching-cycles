"""Algorithms for fixed-confidence best perfect-matching identification.

Algorithms:
  - CSTSAgent             : cycle-game sampling + cycle stopping over full C(M_hat)
  - ACTSAgent             : active-cycle TaS with on-demand violated-cycle augment
  - FWCycleAgent          : Frank-Wolfe-style cycle-game sampling baseline
  - ActionTaSAgent        : action-level game sampling + action-level stopping
  - CombLUCBAgent         : Chen et al. 2014-style CLUCB with second-best matching
  - HungarianLUCBAgent    : scalable CLUCB using Hungarian separation
  - UniformMatchingAgent  : uniform random matching, cycle stopping
  - EdgeUniformAgent      : count-balancing matching, cycle stopping

All agents support optional sparse bipartite graph via `mask` (boolean n x n).
Stopping rules use unit-variance Gaussian time-uniform Chernoff bound
(Howard et al. 2021).
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

from oracles import (
    enumerate_directed_cycles,
    enumerate_directed_cycles_on,
    enumerate_matchings,
    cycle_edges,
    solve_cycle_game,
    solve_cycle_game_vec,
    build_cycle_incidence,
    solve_cycle_game_fw,
    solve_action_game,
)


# -----------------------------------------------------------------------------
# Environment
# -----------------------------------------------------------------------------

class BipartiteMatchingEnv:
    """Stochastic bipartite matching environment with Gaussian unit-variance noise.

    Parameters
    ----------
    mu   : n x n matrix of mean rewards
    mask : optional n x n boolean; sampled edges restricted to mask.
    sigma: noise scale (default 1)
    seed : RNG seed
    """

    def __init__(self, mu, mask=None, sigma=1.0, seed=0):
        self.mu = mu
        self.n = mu.shape[0]
        self.mask = np.ones_like(mu, dtype=bool) if mask is None else mask
        self.sigma = sigma
        self.rng = np.random.default_rng(seed)

    def step(self, matching):
        rewards = np.zeros(self.n)
        for i in range(self.n):
            j = int(matching[i])
            assert self.mask[i, j], f"matched a forbidden edge ({i},{j})"
            rewards[i] = self.mu[i, j] + self.sigma * self.rng.standard_normal()
        return rewards

    def opt_matching(self):
        return best_matching_masked(self.mu, self.mask)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def best_matching_masked(scores, mask=None, NEG=-1e9):
    """Hungarian on masked scores: edges outside mask receive a very negative
    score. Returns permutation sigma with sigma[i] = j the matched column."""
    if mask is None:
        s = scores
    else:
        s = np.where(mask, scores, NEG)
    row, col = linear_sum_assignment(-s)
    return col


def beta_threshold(t, delta, num_competitors):
    """Time-uniform Gaussian confidence threshold:
        beta(t, delta) = log(num_competitors / delta) + 2 log(1 + log t).
    Holds with probability >= 1 - delta uniformly in t for any fixed signed
    +/- 1 vector via Howard et al. 2021 mixture martingales.
    """
    t = max(t, 2)
    return float(np.log(max(num_competitors, 1) / delta) + 2.0 * np.log(1.0 + np.log(t)))


def cycle_stat(mu_rel, N_rel, cycle, eps=1e-12):
    """(delta_+^2 / (2 V), delta, V) for one cycle, diagonal reference."""
    diag, off = cycle_edges(cycle)
    delta = sum(mu_rel[i, j] for i, j in diag) - sum(mu_rel[i, j] for i, j in off)
    V = sum(1.0 / max(N_rel[i, j], eps) for i, j in diag) \
        + sum(1.0 / max(N_rel[i, j], eps) for i, j in off)
    delta_plus = max(delta, 0.0)
    Z = (delta_plus ** 2) / (2.0 * V) if V > 0 else float("inf")
    return Z, delta, V


# -----------------------------------------------------------------------------
# Base agent
# -----------------------------------------------------------------------------

class BaseAgent:
    """Shared state and stopping rule (cycle certificate)."""

    def __init__(self, n, delta, mask=None, sigma=1.0, max_steps=200000,
                 record_allocation=False, allocation_q_star=None, seed=None):
        self.n = n
        self.delta = delta
        self.mask = np.ones((n, n), dtype=bool) if mask is None else mask
        self.sigma = sigma
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)   # seeded for reproducibility
        # Cycles depend on the underlying graph; for K_{n,n} use full enumeration.
        if mask is None or np.all(mask | np.eye(n, dtype=bool)):
            # Either dense K_{n,n} or only mask off the diagonal (no effect).
            self.cycles_canon = enumerate_directed_cycles(n)
            self._dense = True
        else:
            allowed_arcs = set()
            for i in range(n):
                for j in range(n):
                    if i != j and mask[i, j]:
                        allowed_arcs.add((i, j))
            self.cycles_canon = enumerate_directed_cycles_on(n, allowed_arcs)
            self._dense = False
        self.n_cycles = max(len(self.cycles_canon), 1)
        self._fc_key = None   # cache key (col_order bytes) for filtered cycles
        self._fc_val = None   # cached filtered cycle list
        self._inc_key = None  # incidence cache key (matches _fc_key / 'canon')
        self._inc_S = None
        self._inc_A = None
        # Allocation tracking
        self.record_allocation = record_allocation
        self.allocation_q_star = allocation_q_star  # ground-truth q* for distance
        self.allocation_log = []  # list of (t, l1_dist_to_q_star)
        self.reset()

    def reset(self):
        self.N = np.zeros((self.n, self.n))
        self.S = np.zeros((self.n, self.n))
        self.t = 0

    def mu_hat(self):
        return np.where(self.N > 0, self.S / np.maximum(self.N, 1), 0.0)

    def update(self, matching, rewards):
        for i in range(self.n):
            j = int(matching[i])
            self.N[i, j] += 1
            self.S[i, j] += rewards[i]
        self.t += 1
        if self.record_allocation and self.allocation_q_star is not None \
                and (self.t == 1 or self.t % 25 == 0):
            q_emp = self.N / self.t
            d = float(np.abs(q_emp - self.allocation_q_star).sum())
            self.allocation_log.append((int(self.t), d))

    def empirical_best(self):
        return best_matching_masked(self.mu_hat(), self.mask)

    def _filter_cycles(self, col_order):
        """The alternating-cycle class C(M) of the current empirical best
        matching M (given by col_order), expressed in the relabelled frame in
        which M is the diagonal. On dense K_{n,n} this class is invariant under
        relabelling, so cycles_canon is returned directly. On sparse graphs the
        class genuinely changes with M -- filtering cycles_canon would miss the
        longer alternating cycles that appear for non-diagonal M -- so it is
        re-enumerated on the column-permuted graph mask[:, col_order]. Cached on
        col_order: re-enumeration happens only when the empirical best changes."""
        if self._dense:
            return self.cycles_canon
        key = np.ascontiguousarray(col_order).tobytes()
        if key == self._fc_key:
            return self._fc_val
        m_rel = self.mask[:, col_order]
        allowed = {(i, j) for i in range(self.n) for j in range(self.n)
                   if i != j and m_rel[i, j]}
        cyc = enumerate_directed_cycles_on(self.n, allowed)
        self._fc_key = key
        self._fc_val = cyc
        return cyc

    def _incidence(self, col_order):
        """Cached signed/unsigned cycle-edge incidence for the current filtered
        cycle set (keyed like _filter_cycles)."""
        cycles = self._filter_cycles(col_order)
        # Dense returns the invariant cycles_canon (no _fc_key update), so key it
        # by a stable constant; sparse keys by the re-enumerated col_order.
        inc_key = "canon" if (self.mask is None or self._dense) else self._fc_key
        if self._inc_key != inc_key:
            self._inc_S, self._inc_A = build_cycle_incidence(cycles, self.n)
            self._inc_key = inc_key
        return self._inc_S, self._inc_A

    def _zmin(self, col_order, mu_h):
        """min_C Z_C(t) over the filtered cycle set, vectorized via incidence."""
        S, A = self._incidence(col_order)
        mu_rel = mu_h[:, col_order]
        N_rel = self.N[:, col_order]
        delta = S.dot(mu_rel.reshape(-1))
        invN = (1.0 / np.maximum(N_rel, 1e-12)).reshape(-1)
        V = A.dot(invN)
        dpos = np.maximum(delta, 0.0)
        Z = np.where(delta > 0, dpos ** 2 / (2.0 * np.maximum(V, 1e-12)), np.inf)
        return float(Z.min()) if Z.size else float("inf")

    def stopping_check(self):
        """Cycle stopping rule (Theorem 2). Returns (should_stop, recommended)."""
        mu_h = self.mu_hat()
        sigma_hat = best_matching_masked(mu_h, self.mask)
        # Relabel so sigma_hat is the diagonal of the column-permuted matrix.
        col_order = np.array(sigma_hat, dtype=int)
        cycles = self._filter_cycles(col_order)
        # An empty alternating-cycle set certifies optimality only when the graph
        # admits no alternating cycle at all. Otherwise it means the current
        # empirical best is off-support (typical at very low sample counts), for
        # which an empty set is an artifact, not a certificate: keep sampling.
        if len(cycles) == 0 and len(self.cycles_canon) > 0:
            return False, sigma_hat
        n_cyc = self.n_cycles if self.mask is None else max(len(cycles), 1)
        beta = beta_threshold(self.t, self.delta, n_cyc)
        Z_min = self._zmin(col_order, mu_h)
        return (Z_min >= beta), sigma_hat

    def sample_matching(self):
        raise NotImplementedError

    def run(self, env):
        while self.t < self.max_steps:
            matching = self.sample_matching()
            rewards = env.step(matching)
            self.update(matching, rewards)
            should_stop, sigma_hat = self.stopping_check()
            if should_stop:
                return self.t, sigma_hat
        return self.t, self.empirical_best()


def _warmup_matching(self, t):
    """Cyclic shifts of the diagonal as a covering warm-up on K_{n,n}.
    For sparse graphs, fall back to repeated random matchings until each
    allowed edge has been observed.
    """
    if self.mask is None or np.all(self.mask):
        return np.array([(i + t) % self.n for i in range(self.n)], dtype=int)
    # For sparse, use a deterministic 'sparse-warmup': sample the matching
    # that maximizes the min count of its edges among allowed edges.
    target = (np.max(self.N) + 1.0) - self.N
    target = np.where(self.mask, target, -1e9)
    return best_matching_masked(target, self.mask)


# -----------------------------------------------------------------------------
# CSTS
# -----------------------------------------------------------------------------

class CSTSAgent(BaseAgent):
    """Cycle-Separated Track-and-Stop.

    Sampling: track the empirical solution of the cycle game.
    Stopping: cycle certificate (Theorem 2 of main paper).
    """

    def __init__(self, n, delta, **kw):
        self.game_iter = kw.pop("game_iter", 400)
        self.game_lr = kw.pop("game_lr", 0.05)
        self.game_period = kw.pop("game_period", 10)
        self.explore_rate = kw.pop("explore_rate", 0.02)
        self.force_explore = kw.pop("force_explore", True)
        super().__init__(n, delta, **kw)   # seed (if any) flows to BaseAgent
        self.last_q = np.ones((self.n, self.n)) / self.n
        self.last_q_t = -1

    def reset(self):
        super().reset()
        if hasattr(self, "last_q"):
            self.last_q = np.ones((self.n, self.n)) / self.n
            self.last_q_t = -1

    def sample_matching(self):
        if self.t < self.n:
            return _warmup_matching(self, self.t)
        if self.force_explore and self.rng.random() < self.explore_rate:
            if self.mask is None or np.all(self.mask):
                return self.rng.permutation(self.n)
            # Sparse: pick a random feasible matching via the count-balancing
            # heuristic to stay on graph.
            target = -self.N + self.rng.standard_normal(self.N.shape) * 1e-3
            target = np.where(self.mask, target, -1e9)
            return best_matching_masked(target, self.mask)
        mu_h = self.mu_hat()
        sigma_hat = best_matching_masked(mu_h, self.mask)
        col_order = np.array(sigma_hat, dtype=int)
        mu_rel = mu_h[:, col_order]
        N_rel = self.N[:, col_order]
        if self.t - self.last_q_t >= self.game_period:
            m_rel = None if self.mask is None else self.mask[:, col_order]
            cycles = self._filter_cycles(col_order)
            inc_key = "canon" if self.mask is None else self._fc_key
            if self._inc_key != inc_key:
                self._inc_S, self._inc_A = build_cycle_incidence(cycles, self.n)
                self._inc_key = inc_key
            self.last_q = solve_cycle_game_vec(
                mu_rel, cycles, self._inc_S, self._inc_A, mask=m_rel,
                n_iter=self.game_iter, lr=self.game_lr)
            self.last_q_t = self.t
        q_rel = self.last_q
        target = self.t * q_rel - N_rel
        if self.mask is not None:
            target = np.where(self.mask[:, col_order], target, -1e9)
        sigma_track_rel = best_matching_masked(target,
            None if self.mask is None else self.mask[:, col_order])
        sigma_orig = np.array([col_order[c] for c in sigma_track_rel], dtype=int)
        return sigma_orig


class FWCycleAgent(BaseAgent):
    """Frank-Wolfe-style cycle-game Track-and-Stop baseline.

    This baseline keeps the same certified cycle stopping rule as CSTS but
    computes the sampling allocation with a projection-free Frank-Wolfe solver
    over the matching polytope. It is a safe implementation of the
    oracle-efficient FW sampling idea for this paper's cycle game.
    """

    def __init__(self, n, delta, **kw):
        self.game_iter = kw.pop("game_iter", 80)
        self.game_period = kw.pop("game_period", 10)
        self.explore_rate = kw.pop("explore_rate", 0.02)
        self.force_explore = kw.pop("force_explore", True)
        super().__init__(n, delta, **kw)
        self.last_q = np.ones((self.n, self.n)) / self.n
        self.last_q_t = -1

    def reset(self):
        super().reset()
        if hasattr(self, "last_q"):
            self.last_q = np.ones((self.n, self.n)) / self.n
            self.last_q_t = -1

    def sample_matching(self):
        if self.t < self.n:
            return _warmup_matching(self, self.t)
        if self.force_explore and self.rng.random() < self.explore_rate:
            target = -self.N + self.rng.standard_normal(self.N.shape) * 1e-3
            target = np.where(self.mask, target, -1e9)
            return best_matching_masked(target, self.mask)
        mu_h = self.mu_hat()
        sigma_hat = best_matching_masked(mu_h, self.mask)
        col_order = np.array(sigma_hat, dtype=int)
        mu_rel = mu_h[:, col_order]
        N_rel = self.N[:, col_order]
        if self.t - self.last_q_t >= self.game_period:
            m_rel = self.mask[:, col_order]
            cycles = [c for c in self.cycles_canon
                      if all(m_rel[c[r], c[(r + 1) % len(c)]] for r in range(len(c)))]
            self.last_q = solve_cycle_game_fw(
                mu_rel, cycles, mask=m_rel, n_iter=self.game_iter)
            self.last_q_t = self.t
        q_rel = self.last_q
        target = self.t * q_rel - N_rel
        target = np.where(self.mask[:, col_order], target, -1e9)
        sigma_track_rel = best_matching_masked(target, self.mask[:, col_order])
        sigma_orig = np.array([col_order[c] for c in sigma_track_rel], dtype=int)
        return sigma_orig


# -----------------------------------------------------------------------------
# ACTS: Active-Cycle Track-and-Stop
# -----------------------------------------------------------------------------

class ACTSAgent(BaseAgent):
    """Active-Cycle Track-and-Stop (Algorithm 2 of main paper).

    Maintains a small active set A_t of violated cycles. Solves the restricted
    cycle game over A_t only. Each round calls a separation oracle to find the
    worst cycle in C(M_hat); augments A_t if violated.

    Separation oracle (brute force): exact enumeration over C(M_hat).
    The polynomial-time Dinkelbach approximate oracle (Theorem of main paper)
    is implementable as a drop-in replacement; we use brute force here for
    correctness verification on instances where enumeration is tractable.
    """

    def __init__(self, n, delta, **kw):
        self.game_iter = kw.pop("game_iter", 80)
        self.game_lr = kw.pop("game_lr", 0.05)
        self.game_period = kw.pop("game_period", 5)
        self.explore_rate = kw.pop("explore_rate", 0.02)
        self.sep_period = kw.pop("sep_period", 1)
        self.violation_tol = kw.pop("violation_tol", 1e-6)
        super().__init__(n, delta, **kw)
        self.last_q = np.ones((self.n, self.n)) / self.n
        self.last_q_t = -1
        self.last_M_hat = None
        self.active = []  # list of cycle tuples (in column-permuted frame)
        self.active_history = []  # (t, |A_t|)

    def reset(self):
        super().reset()
        if hasattr(self, "last_q"):
            self.last_q = np.ones((self.n, self.n)) / self.n
            self.last_q_t = -1
            self.last_M_hat = None
            self.active = []
            self.active_history = []

    def _cycles_in_mhat_frame(self, col_order):
        """The alternating-cycle class C(M) of the empirical best M (col_order)
        in the relabelled frame; delegates to the corrected _filter_cycles,
        which re-enumerates on sparse graphs (see BaseAgent._filter_cycles)."""
        return self._filter_cycles(col_order)

    def sample_matching(self):
        if self.t < self.n:
            return _warmup_matching(self, self.t)
        if self.rng.random() < self.explore_rate:
            if self.mask is None or np.all(self.mask):
                return self.rng.permutation(self.n)
            target = -self.N + self.rng.standard_normal(self.N.shape) * 1e-3
            target = np.where(self.mask, target, -1e9)
            return best_matching_masked(target, self.mask)
        mu_h = self.mu_hat()
        sigma_hat = best_matching_masked(mu_h, self.mask)
        col_order = np.array(sigma_hat, dtype=int)
        # Reset active set if best matching changed
        if self.last_M_hat is None or not np.array_equal(self.last_M_hat, sigma_hat):
            self.active = []
            self.last_M_hat = sigma_hat.copy()
        mu_rel = mu_h[:, col_order]
        N_rel = self.N[:, col_order]
        cycles_full = self._cycles_in_mhat_frame(col_order)
        # Separation: find worst cycle in full set under current q
        if (self.t % self.sep_period) == 0:
            q_rel = self.last_q
            worst_phi = float("inf")
            worst_cyc = None
            for cyc in cycles_full:
                phi = self._phi_emp(mu_rel, q_rel, cyc)
                if phi < worst_phi:
                    worst_phi = phi
                    worst_cyc = cyc
            if worst_cyc is not None:
                # Augment if violated relative to current active min
                if not self.active:
                    self.active.append(worst_cyc)
                else:
                    active_min = min(self._phi_emp(mu_rel, q_rel, c) for c in self.active)
                    if worst_phi < active_min - self.violation_tol:
                        self.active.append(worst_cyc)
        # Solve restricted cycle game over self.active
        if self.t - self.last_q_t >= self.game_period and self.active:
            if self.mask is None:
                m_rel = None
            else:
                m_rel = self.mask[:, col_order]
            self.last_q = solve_cycle_game(
                mu_rel, self.active, mask=m_rel,
                n_iter=self.game_iter, lr=self.game_lr)
            self.last_q_t = self.t
        self.active_history.append((int(self.t), len(self.active)))
        q_rel = self.last_q
        target = self.t * q_rel - N_rel
        if self.mask is not None:
            target = np.where(self.mask[:, col_order], target, -1e9)
        sigma_track_rel = best_matching_masked(
            target, None if self.mask is None else self.mask[:, col_order])
        sigma_orig = np.array([col_order[c] for c in sigma_track_rel], dtype=int)
        return sigma_orig

    def _phi_emp(self, mu_rel, q_rel, cyc, eps=1e-12):
        """Empirical phi_C(q) = Delta_C^2 / (2 V_C(q))."""
        diag, off = cycle_edges(cyc)
        delta = sum(mu_rel[i, j] for i, j in diag) - sum(mu_rel[i, j] for i, j in off)
        V = sum(1.0 / max(q_rel[i, j], eps) for i, j in diag) \
            + sum(1.0 / max(q_rel[i, j], eps) for i, j in off)
        if V <= 0 or delta <= 0:
            return 0.0
        return (delta ** 2) / (2.0 * V)

    def stopping_check(self):
        """Certified ACTS stopping over the full cycle class.

        The active set affects allocation search only.  Stopping uses the same
        certified global cycle check as CSTS, matching Algorithm 2 in the paper.
        """
        mu_h = self.mu_hat()
        sigma_hat = best_matching_masked(mu_h, self.mask)
        col_order = np.array(sigma_hat, dtype=int)
        mu_rel = mu_h[:, col_order]
        N_rel = self.N[:, col_order]
        cycles_full = self._cycles_in_mhat_frame(col_order)
        beta = beta_threshold(self.t, self.delta, max(len(cycles_full), 1))
        Z_min = float("inf")
        for cyc in cycles_full:
            Z, _, _ = cycle_stat(mu_rel, N_rel, cyc)
            if Z < Z_min:
                Z_min = Z
        return (Z_min >= beta), sigma_hat


# -----------------------------------------------------------------------------
# Action-level Track-and-Stop
# -----------------------------------------------------------------------------

class ActionTaSAgent(BaseAgent):
    """Generic action-level Track-and-Stop.

    Sampling: track q^*_action = argmax_q min_{M != M_hat} Δ(M)^2/(2 V_M(q)).
    Stopping: GLR-style action-level certificate over all M != M_hat.

    Requires enumeration of matchings; use only for n <= 7 (n! grows fast).
    """

    def __init__(self, n, delta, **kw):
        self.game_iter = kw.pop("game_iter", 80)
        self.game_lr = kw.pop("game_lr", 0.05)
        self.game_period = kw.pop("game_period", 10)
        self.explore_rate = kw.pop("explore_rate", 0.02)
        self.force_explore = kw.pop("force_explore", True)
        super().__init__(n, delta, **kw)
        self.matchings = enumerate_matchings(n)
        # Filter to feasible matchings under mask
        if self.mask is not None and not np.all(self.mask):
            self.matchings = [M for M in self.matchings
                              if all(self.mask[i, M[i]] for i in range(n))]
        self.n_matchings = len(self.matchings)
        self.last_q = np.ones((self.n, self.n)) / self.n
        self.last_q_t = -1

    def reset(self):
        super().reset()
        if hasattr(self, "last_q"):
            self.last_q = np.ones((self.n, self.n)) / self.n
            self.last_q_t = -1

    def stopping_check(self):
        """Action-level GLR stopping: stop when min_{M != M_hat} φ_M >= β_action."""
        mu_h = self.mu_hat()
        sigma_hat = best_matching_masked(mu_h, self.mask)
        sigma_hat_t = tuple(int(x) for x in sigma_hat)
        # Number of action-level competitors (excludes M_hat itself).
        beta = beta_threshold(self.t, self.delta, max(self.n_matchings - 1, 1))
        Z_min = float("inf")
        for M in self.matchings:
            Mt = tuple(M)
            if Mt == sigma_hat_t:
                continue
            delta = sum(mu_h[i, sigma_hat_t[i]] - mu_h[i, Mt[i]] for i in range(self.n))
            if delta <= 0:
                Z_min = 0.0
                break
            V = 0.0
            for i in range(self.n):
                if sigma_hat_t[i] != Mt[i]:
                    V += 1.0 / max(self.N[i, sigma_hat_t[i]], 1e-12)
                    V += 1.0 / max(self.N[i, Mt[i]], 1e-12)
            Z = delta ** 2 / (2.0 * V)
            if Z < Z_min:
                Z_min = Z
        return (Z_min >= beta), sigma_hat

    def sample_matching(self):
        if self.t < self.n:
            return _warmup_matching(self, self.t)
        if self.force_explore and self.rng.random() < self.explore_rate:
            if self.mask is None or np.all(self.mask):
                return self.rng.permutation(self.n)
            target = -self.N + self.rng.standard_normal(self.N.shape) * 1e-3
            target = np.where(self.mask, target, -1e9)
            return best_matching_masked(target, self.mask)
        mu_h = self.mu_hat()
        sigma_hat = best_matching_masked(mu_h, self.mask)
        sigma_hat_t = tuple(int(x) for x in sigma_hat)
        # Relabel so M_hat is diagonal for game solver
        col_order = np.array(sigma_hat, dtype=int)
        mu_rel = mu_h[:, col_order]
        N_rel = self.N[:, col_order]
        # Express matchings in the relabelled coordinate
        rel_matchings = []
        for M in self.matchings:
            # j_rel = position of column M[i] in col_order
            rel = [int(np.where(col_order == M[i])[0][0]) for i in range(self.n)]
            rel_matchings.append(tuple(rel))
        Mstar_rel = tuple(range(self.n))
        if self.t - self.last_q_t >= self.game_period:
            m_rel = None if self.mask is None else self.mask[:, col_order]
            self.last_q = solve_action_game(
                mu_rel, rel_matchings, mask=m_rel,
                Mstar=Mstar_rel, n_iter=self.game_iter, lr=self.game_lr)
            self.last_q_t = self.t
        q_rel = self.last_q
        target = self.t * q_rel - N_rel
        if self.mask is not None:
            target = np.where(self.mask[:, col_order], target, -1e9)
        sigma_track_rel = best_matching_masked(target,
            None if self.mask is None else self.mask[:, col_order])
        sigma_orig = np.array([col_order[c] for c in sigma_track_rel], dtype=int)
        return sigma_orig


# -----------------------------------------------------------------------------
# Comb-LUCB (Chen et al. 2014 style)
# -----------------------------------------------------------------------------

class CombLUCBAgent(BaseAgent):
    """CombLUCB-PAC (Chen et al. 2014): classical combinatorial LUCB.

    Maintain per-edge Chernoff radii. At each round,
      p_t = argmax_M sum_e mu_hat_e            (empirical best matching)
      q_t = argmax_{M != p_t} sum_e (mu_hat_e + c_e)   (best-UCB challenger)
    Stop when sum_e lcb on p_t > sum_e ucb on q_t.
    Sample: alternate between p_t and q_t.

    Requires enumeration of matchings to find the strict-second-best by UCB.
    """

    def __init__(self, n, delta, **kw):
        super().__init__(n, delta, **kw)
        self.matchings = enumerate_matchings(n)
        if self.mask is not None and not np.all(self.mask):
            self.matchings = [M for M in self.matchings
                              if all(self.mask[i, M[i]] for i in range(n))]
        self.last_p = None
        self.last_q = None
        self._side = 0  # alternation flag

    def _edge_radius(self):
        beta = beta_threshold(self.t, self.delta, self.n * self.n)
        return np.sqrt(2.0 * beta / np.maximum(self.N, 1.0))

    def _best_and_challenger(self):
        mu_h = self.mu_hat()
        c = self._edge_radius()
        ucb = mu_h + c
        lcb = mu_h - c
        # Best by empirical mean
        sigma_best = best_matching_masked(mu_h, self.mask)
        sigma_best_t = tuple(int(x) for x in sigma_best)
        # Challenger: best by UCB excluding sigma_best
        best_M = None
        best_val = -float("inf")
        for M in self.matchings:
            if tuple(M) == sigma_best_t:
                continue
            v = sum(ucb[i, M[i]] for i in range(self.n))
            if v > best_val:
                best_val = v
                best_M = M
        challenger = np.array(best_M, dtype=int) if best_M is not None else sigma_best.copy()
        return sigma_best, challenger, lcb, ucb

    def stopping_check(self):
        sigma_best, challenger, lcb, ucb = self._best_and_challenger()
        if all(challenger[i] == sigma_best[i] for i in range(self.n)):
            return False, sigma_best
        lcb_best = sum(lcb[i, sigma_best[i]] for i in range(self.n))
        ucb_chal = sum(ucb[i, challenger[i]] for i in range(self.n))
        self.last_p = sigma_best
        self.last_q = challenger
        return (lcb_best > ucb_chal), sigma_best

    def sample_matching(self):
        if self.t < self.n:
            return _warmup_matching(self, self.t)
        # If stopping_check has not run yet at time t, compute p_t and q_t now.
        if self.last_p is None or self.last_q is None:
            self._best_and_challenger()
            p, q, _, _ = self._best_and_challenger()
            self.last_p, self.last_q = p, q
        # Alternate p_t and q_t
        self._side ^= 1
        return self.last_p if self._side == 0 else self.last_q


class HungarianLUCBAgent(BaseAgent):
    """CombLUCB-style baseline with polynomial matching oracles.

    This is the same LUCB principle as CombLUCBAgent, but avoids enumerating all
    matchings.  The best empirical matching is one Hungarian call.  The best-UCB
    challenger different from the empirical best is found exactly by solving n
    Hungarian subproblems, each forbidding one edge of the empirical best, and
    taking the best feasible result.  Any different perfect matching omits at
    least one edge of the empirical best, so this separation is exact.
    """

    def __init__(self, n, delta, **kw):
        super().__init__(n, delta, **kw)
        self.last_p = None
        self.last_q = None
        self._side = 0

    def _edge_radius(self):
        beta = beta_threshold(self.t, self.delta, self.n * self.n)
        return np.sqrt(2.0 * beta / np.maximum(self.N, 1.0))

    def _best_challenger_by_forbidden_edges(self, scores, sigma_best):
        best_M = None
        best_val = -float("inf")
        for i_forbid in range(self.n):
            mask2 = self.mask.copy()
            mask2[i_forbid, int(sigma_best[i_forbid])] = False
            # Skip if the forbidden-edge graph has no feasible perfect matching.
            sigma = best_matching_masked(scores, mask2)
            if not all(mask2[i, sigma[i]] for i in range(self.n)):
                continue
            if all(sigma[i] == sigma_best[i] for i in range(self.n)):
                continue
            val = sum(scores[i, sigma[i]] for i in range(self.n))
            if val > best_val:
                best_val = val
                best_M = sigma
        return sigma_best.copy() if best_M is None else np.array(best_M, dtype=int)

    def _best_and_challenger(self):
        mu_h = self.mu_hat()
        c = self._edge_radius()
        ucb = mu_h + c
        lcb = mu_h - c
        sigma_best = best_matching_masked(mu_h, self.mask)
        challenger = self._best_challenger_by_forbidden_edges(ucb, sigma_best)
        return sigma_best, challenger, lcb, ucb

    def stopping_check(self):
        sigma_best, challenger, lcb, ucb = self._best_and_challenger()
        if all(challenger[i] == sigma_best[i] for i in range(self.n)):
            return False, sigma_best
        lcb_best = sum(lcb[i, sigma_best[i]] for i in range(self.n))
        ucb_chal = sum(ucb[i, challenger[i]] for i in range(self.n))
        self.last_p = sigma_best
        self.last_q = challenger
        return (lcb_best > ucb_chal), sigma_best

    def sample_matching(self):
        if self.t < self.n:
            return _warmup_matching(self, self.t)
        if self.last_p is None or self.last_q is None:
            p, q, _, _ = self._best_and_challenger()
            self.last_p, self.last_q = p, q
        self._side ^= 1
        return self.last_p if self._side == 0 else self.last_q


# -----------------------------------------------------------------------------
# Uniform and Edge-Uniform baselines
# -----------------------------------------------------------------------------

class UniformMatchingAgent(BaseAgent):
    """Uniformly random feasible matching each round; cycle stopping rule."""

    def __init__(self, n, delta, **kw):
        super().__init__(n, delta, **kw)

    def sample_matching(self):
        if self.t < self.n:
            return _warmup_matching(self, self.t)
        if self.mask is None or np.all(self.mask):
            return self.rng.permutation(self.n)
        target = self.rng.standard_normal(self.N.shape)
        target = np.where(self.mask, target, -1e9)
        return best_matching_masked(target, self.mask)


class EdgeUniformAgent(BaseAgent):
    """Greedy count-balancing matching; cycle stopping rule."""

    def __init__(self, n, delta, **kw):
        super().__init__(n, delta, **kw)

    def sample_matching(self):
        if self.t < self.n:
            return _warmup_matching(self, self.t)
        target = (np.max(self.N) + 1.0) - self.N
        if self.mask is not None:
            target = np.where(self.mask, target, -1e9)
        return best_matching_masked(target, self.mask)
