"""Oracle-budget sensitivity for the cycle-game solver (Table A5).

Reports (a) achieved game objective max_q min_C phi_C(q) relative to a
2000-iteration reference, and (b) practical stopping time tau across
projected-subgradient budgets {40, 80, 160, 400}.
"""
import sys, os, json, time
import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DERIVED_DIR = os.path.join(os.path.dirname(HERE), "derived_instances")

from csts import (CSTSAgent, BipartiteMatchingEnv, best_matching_masked,
                  cycle_edges)
from oracles import build_cycle_incidence, solve_cycle_game_vec
from instances import single_cycle_instance, multi_cycle_trap_instance

np.seterr(all="ignore")
OUT = os.path.join("results", "oracle_sensitivity.json")
ITERS = [40, 80, 160, 400]
REF_ITER = 2000


def game_objective(mu, mask, n_iter):
    """max_q min_C phi_C(q) reached by the vectorized solver at this budget."""
    n = mu.shape[0]
    ag = CSTSAgent(n, 0.05, mask=mask, max_steps=10)
    col = np.array(best_matching_masked(mu, mask), dtype=int)
    cyc = ag._filter_cycles(col)
    S, A = build_cycle_incidence(cyc, n)
    m_rel = None if mask is None else mask[:, col]
    q = solve_cycle_game_vec(mu[:, col], cyc, S, A, mask=m_rel,
                             n_iter=n_iter, patience=max(25, n_iter))
    mu_rel = mu[:, col]
    phis = []
    for c in cyc:
        d, o = cycle_edges(c)
        dd = sum(mu_rel[i, j] for i, j in d) - sum(mu_rel[i, j] for i, j in o)
        V = sum(1.0 / max(q[i, j], 1e-12) for i, j in d) + \
            sum(1.0 / max(q[i, j], 1e-12) for i, j in o)
        if V > 0 and dd > 0:
            phis.append((max(dd, 0.0) ** 2) / (2.0 * V))
    return float(min(phis)) if phis else 0.0


def _tau_trial(args):
    np.seterr(all="ignore")
    mu, mask, seed, game_iter, max_steps = args
    n = mu.shape[0]
    env = BipartiteMatchingEnv(mu, mask=mask, sigma=1.0, seed=seed)
    ag = CSTSAgent(n, 0.05, mask=mask, sigma=1.0, max_steps=max_steps,
                   seed=seed, game_iter=game_iter)
    tau, rec = ag.run(env)
    opt = env.opt_matching()
    return int(tau), bool(all(rec[i] == opt[i] for i in range(n)))


def tau_at(mu, mask, game_iter, seeds, max_steps=5000):
    args = [(mu, mask, s, game_iter, max_steps) for s in range(seeds)]
    with Pool(min(20, seeds)) as pool:
        res = pool.map(_tau_trial, args)
    taus = [r[0] for r in res]
    return round(float(np.mean(taus))), sum(int(r[1]) for r in res)


def run(name, mu, mask, seeds):
    ref = game_objective(mu, mask, REF_ITER)
    rows = {}
    for it in ITERS:
        obj = game_objective(mu, mask, it)
        tau, ncorr = tau_at(mu, mask, it, seeds)
        rows[str(it)] = {"obj": obj, "ratio": obj / ref if ref > 0 else 0.0,
                         "tau": tau, "correct": ncorr, "seeds": seeds}
        print(f"  {name:10s} iters={it:4d}  ratio={rows[str(it)]['ratio']:.4f}"
              f"  tau={tau}  correct={ncorr}/{seeds}", flush=True)
    return {"ref_obj": ref, "iters": rows}


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out = {}
    mu, mask = single_cycle_instance(n=4, gap=0.6)
    out["single K44"] = run("single", mu, mask, 20)
    mu, mask = multi_cycle_trap_instance(n=6, gap_short=0.5, gap_long=2.0)
    out["trap K66"] = run("trap", mu, mask, 20)
    rev = np.load(os.path.join(DERIVED_DIR, "reviewer.npz"))
    out["reviewer n40"] = run("reviewer", rev["mu"], rev["mask"].astype(bool), 20)
    men = np.load(os.path.join(DERIVED_DIR, "mentor.npz"))
    out["mentor n24"] = run("mentor", men["mu"], men["mask"].astype(bool), 20)
    json.dump(out, open(OUT, "w"), indent=2)
    print("saved", OUT, flush=True)
