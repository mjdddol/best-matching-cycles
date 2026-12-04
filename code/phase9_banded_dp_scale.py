"""Specialized exact scaling on the banded sparse family (Proposition 4, Table A16).

The banded graph has diagonal edges and adjacent swaps
    (i,i+1), (i+1,i), i=0,...,n-2.
Perfect matchings are monomer-domino tilings of a path, solved in O(n) via
dynamic programming; stopping evaluates the full alternating-cycle class
C(M_hat) of the empirical best matching M_hat.
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from csts import beta_threshold
from oracles import enumerate_directed_cycles_on, cycle_edges


def log10_fib_matchings(n):
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    return float((n + 1) * np.log10(phi) - 0.5 * np.log10(5.0))


def _banded_mask(n):
    m = np.eye(n, dtype=bool)
    for i in range(n - 1):
        m[i, i + 1] = True
        m[i + 1, i] = True
    return m


def _sigma_from_swaps(swaps, n):
    sigma = np.arange(n)
    i = 0
    while i < n:
        if i < n - 1 and swaps[i]:
            sigma[i] = i + 1
            sigma[i + 1] = i
            i += 2
        else:
            i += 1
    return sigma


def _edge_muN(a, s, md, mu, mw, n_diag, n_up, n_down, eps=1e-12):
    """Empirical mean and count of the banded edge (row a, col s)."""
    if s == a:
        return md[a], n_diag[a]
    if s == a + 1:
        return mu[a], n_up[a]
    if s == a - 1:
        return mw[a - 1], n_down[a - 1]
    return -1e9, eps  # non-banded edge (never in an alternating cycle here)


BANDED_TSTAR = 64.7599


def banded_means(n, gap=0.6, baseline=0.5):
    diag = np.full(n, baseline, dtype=float)
    up = np.full(n - 1, baseline - gap / 2.0, dtype=float)
    down = np.full(n - 1, baseline - gap / 2.0, dtype=float)
    return diag, up, down


def best_path_matching(diag_score, up_score, down_score):
    """Max-weight monomer-domino tiling.

    Returns a boolean swap array s of length n-1.  s[i]=True means using the
    two off-diagonal edges (i,i+1),(i+1,i); otherwise uncovered vertices use
    diagonal monomers.
    """
    n = len(diag_score)
    dp = np.zeros(n + 1, dtype=float)
    take = np.zeros(n + 1, dtype=np.int8)
    dp[1] = diag_score[0]
    for k in range(2, n + 1):
        monomer = dp[k - 1] + diag_score[k - 1]
        domino = dp[k - 2] + up_score[k - 2] + down_score[k - 2]
        if domino > monomer:
            dp[k] = domino
            take[k] = 1
        else:
            dp[k] = monomer
            take[k] = 0
    swaps = np.zeros(n - 1, dtype=bool)
    k = n
    while k > 0:
        if take[k] == 1:
            swaps[k - 2] = True
            k -= 2
        else:
            k -= 1
    return swaps


def matching_edges_from_swaps(swaps, n):
    diag_idx = []
    up_idx = []
    down_idx = []
    i = 0
    while i < n:
        if i < n - 1 and swaps[i]:
            up_idx.append(i)
            down_idx.append(i)
            i += 2
        else:
            diag_idx.append(i)
            i += 1
    return diag_idx, up_idx, down_idx


def cycle_certificate_stop(md, mu, mw, n_diag, n_up, n_down, swaps, delta,
                           mask, t, cache):
    """Exact stopping over the FULL alternating-cycle class C(M_hat) of the
    empirical best matching M_hat (given by swaps), not only the n-1 diagonal
    adjacent swaps. A non-diagonal M_hat is a monomer-domino tiling whose
    alternating cycles include longer intervals (up to Theta(n^2)); they are
    enumerated on the relabelled banded graph mask[:, sigma] and cached on
    swaps, then each Z_C is evaluated from the banded arrays."""
    n = len(md)
    sigma = _sigma_from_swaps(swaps, n)
    key = swaps.tobytes()
    if cache.get("key") == key:
        cyc = cache["cyc"]
    else:
        mask_rel = mask[:, sigma]
        allowed = {(a, b) for a in range(n) for b in range(n)
                   if a != b and mask_rel[a, b]}
        cyc = enumerate_directed_cycles_on(n, allowed)
        cache["key"] = key
        cache["cyc"] = cyc
    beta = beta_threshold(t, delta, max(len(cyc), 1))
    z_min = float("inf")
    eps = 1e-12
    for c in cyc:
        diag, off = cycle_edges(c)
        dsum = 0.0
        vsum = 0.0
        for (a, b) in diag:            # M_hat edge: original (a, sigma[a])
            val, Ne = _edge_muN(a, int(sigma[b]), md, mu, mw,
                                n_diag, n_up, n_down)
            dsum += val
            vsum += 1.0 / max(Ne, eps)
        for (a, b) in off:             # added edge: original (a, sigma[b])
            val, Ne = _edge_muN(a, int(sigma[b]), md, mu, mw,
                                n_diag, n_up, n_down)
            dsum -= val
            vsum += 1.0 / max(Ne, eps)
        z = max(dsum, 0.0) ** 2 / (2.0 * vsum)
        z_min = min(z_min, z)
    return z_min >= beta, z_min, beta


def run_once(n, delta, seed, max_steps, gap=0.6, explore=0.02):
    rng = np.random.default_rng(seed)
    true_diag, true_up, true_down = banded_means(n, gap=gap)
    mask = _banded_mask(n)
    cache = {}
    n_diag = np.zeros(n)
    s_diag = np.zeros(n)
    n_up = np.zeros(n - 1)
    s_up = np.zeros(n - 1)
    n_down = np.zeros(n - 1)
    s_down = np.zeros(n - 1)

    def means():
        md = np.divide(s_diag, np.maximum(n_diag, 1.0))
        mu = np.divide(s_up, np.maximum(n_up, 1.0))
        mw = np.divide(s_down, np.maximum(n_down, 1.0))
        return md, mu, mw

    for t in range(max_steps):
        md, mu, mw = means()
        if t < 3:
            # Deterministic coverage: diagonal, even swaps, odd swaps.
            swaps = np.zeros(n - 1, dtype=bool)
            if t == 1:
                swaps[0::2] = True
            elif t == 2:
                swaps[1::2] = True
        else:
            if rng.random() < explore:
                d_score = -n_diag + 1e-3 * rng.standard_normal(n)
                u_score = -n_up + 1e-3 * rng.standard_normal(n - 1)
                w_score = -n_down + 1e-3 * rng.standard_normal(n - 1)
            else:
                emp_swaps = best_path_matching(md, mu, mw)
                # Track the currently most ambiguous adjacent cycles by
                # count-balancing their four edges.
                d_target = -n_diag.copy()
                u_target = -n_up.copy()
                w_target = -n_down.copy()
                for i in range(n - 1):
                    local_min = min(n_diag[i], n_diag[i + 1], n_up[i], n_down[i])
                    boost = 1.0 / (1.0 + local_min)
                    d_target[i] += boost
                    d_target[i + 1] += boost
                    u_target[i] += boost
                    w_target[i] += boost
                d_score, u_score, w_score = d_target, u_target, w_target
            swaps = best_path_matching(d_score, u_score, w_score)

        diag_idx, up_idx, down_idx = matching_edges_from_swaps(swaps, n)
        for i in diag_idx:
            n_diag[i] += 1
            s_diag[i] += true_diag[i] + rng.standard_normal()
        for i in up_idx:
            n_up[i] += 1
            s_up[i] += true_up[i] + rng.standard_normal()
        for i in down_idx:
            n_down[i] += 1
            s_down[i] += true_down[i] + rng.standard_normal()

        if t >= 3:
            md, mu, mw = means()
            rec = best_path_matching(md, mu, mw)
            stop, z_min, beta = cycle_certificate_stop(
                md, mu, mw, n_diag, n_up, n_down, rec, delta, mask, t + 1, cache)
            if stop:
                return {
                    "tau": t + 1,
                    "error": int(rec.any()),  # true optimum is all diagonal
                    "z_min": float(z_min),
                    "beta": float(beta),
                }
    md, mu, mw = means()
    rec = best_path_matching(md, mu, mw)
    return {"tau": max_steps, "error": int(rec.any()), "z_min": None, "beta": None}


def main():
    import sys as _sys
    _sys.setrecursionlimit(50000)  # long alternating cycles at n=1000 (DFS depth ~ n)
    p = argparse.ArgumentParser()
    p.add_argument("--outdir", default="results")
    p.add_argument("--ns", nargs="+", type=int, default=[200, 500, 1000])
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--delta", type=float, default=0.05)
    p.add_argument("--max_steps", type=int, default=20000)
    args = p.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    rows = []
    for n in args.ns:
        print(f"=== banded-DP n={n} ===", flush=True)
        taus, runtimes, errors = [], [], 0
        for seed in range(args.seeds):
            t0 = time.time()
            res = run_once(n, args.delta, seed, args.max_steps)
            rt = time.time() - t0
            taus.append(res["tau"])
            runtimes.append(rt)
            errors += res["error"]
            print(f"  seed={seed}: tau={res['tau']} sec={rt:.2f} err={res['error']}",
                  flush=True)
        row = {
            "case": "banded-DP",
            "n": n,
            "n_cycles": n - 1,
            "n_matchings_log10": log10_fib_matchings(n),
            "Tstar_cyc": BANDED_TSTAR,
            "algorithm": "BandedDP-Cert",
            "taus": taus,
            "runtimes": runtimes,
            "tau_mean": float(np.mean(taus)),
            "runtime_mean": float(np.mean(runtimes)),
            "errors": errors,
            "seeds": args.seeds,
            "max_steps": args.max_steps,
        }
        print(f"  mean tau={row['tau_mean']:.0f}, sec={row['runtime_mean']:.2f}, "
              f"errors={errors}/{args.seeds}", flush=True)
        rows.append(row)
    out = os.path.join(args.outdir, "p9_banded_dp_scale.json")
    with open(out, "w") as f:
        json.dump({"rows": rows}, f, indent=2)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
