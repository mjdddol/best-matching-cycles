"""Certified vs practical boundary comparison on representative instances.

Compares:
  - CSTS-practical : local-cardinality practical boundary
  - CSTS-certified : self-normalized certified boundary (Lemma 2 and Theorem 3)
  - Action TaS     : action-level Track-and-Stop (where enumeration is feasible)
"""
import sys, os, json
import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DERIVED_DIR = os.path.join(os.path.dirname(HERE), "derived_instances")

from csts import CSTSAgent, ActionTaSAgent, BipartiteMatchingEnv, best_matching_masked
from instances import (single_cycle_instance, multi_cycle_trap_instance,
                       sparse_bipartite_instance)


class CSTSAgentSN(CSTSAgent):
    """CSTS with the certified self-normalized stopping boundary (Lemma 2)."""
    def stopping_check(self):
        mu_h = self.mu_hat()
        sigma_hat = best_matching_masked(mu_h, self.mask)
        col_order = np.array(sigma_hat, dtype=int)
        if len(self._filter_cycles(col_order)) == 0 and len(self.cycles_canon) > 0:
            return False, sigma_hat
        Nvals = self.N.reshape(-1) if self.mask is None else self.N[self.mask]
        Nmin = max(float(np.min(Nvals)), 1.0)
        D_t = 0.5 * float(np.sum(np.log1p(Nvals)))
        beta_sn = (1.0 + 1.0 / Nmin) * (np.log(1.0 / self.delta) + D_t)
        Z_min = self._zmin(col_order, mu_h)
        return (Z_min >= beta_sn), sigma_hat

OUT = os.path.join(HERE, "results_certified", "certified_all.json")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
STORE = {}

PRACT = ("CSTS-practical", CSTSAgent)
CERT = ("CSTS-certified", CSTSAgentSN)
ACTION = ("ActionTaS", ActionTaSAgent)


def trial(agent_cls, mu, mask, delta, seed, max_steps):
    n = mu.shape[0]
    env = BipartiteMatchingEnv(mu, mask=mask, sigma=1.0, seed=seed)
    ag = agent_cls(n, delta, mask=mask, sigma=1.0, max_steps=max_steps, seed=seed)
    tau, rec = ag.run(env)
    opt = env.opt_matching()
    correct = bool(all(rec[i] == opt[i] for i in range(n)))
    return int(tau), correct


def _trial_wrap(args):
    np.seterr(all="ignore")
    cls, mu, mask, delta, seed, max_steps = args
    return trial(cls, mu, mask, delta, seed, max_steps)


def summarize(taus):
    a = np.array(taus, dtype=float)
    return {
        "mean": float(a.mean()),
        "se": float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0,
        "median": float(np.median(a)),
        "q1": float(np.percentile(a, 25)),
        "q3": float(np.percentile(a, 75)),
        "min": int(a.min()), "max": int(a.max()),
    }


def run_instance(name, mu, mask, methods, seeds, max_steps, delta=0.05):
    print(f"\n=== {name} (n={mu.shape[0]}, seeds={seeds}, max_steps={max_steps}) ===",
          flush=True)
    for label, cls in methods:
        args = [(cls, mu, mask, delta, s, max_steps) for s in range(seeds)]
        with Pool(min(38, seeds)) as pool:
            results = pool.map(_trial_wrap, args)
        taus = [r[0] for r in results]
        ncorr = sum(int(r[1]) for r in results)
        st = summarize(taus)
        st.update({"correct": ncorr, "seeds": seeds, "taus": taus})
        STORE.setdefault(name, {})[label] = st
        json.dump(STORE, open(OUT, "w"), indent=2)  # incremental
        print(f"  {label:16s} correct={ncorr}/{seeds}  "
              f"mean={st['mean']:.0f}+/-{st['se']:.0f}  "
              f"median={st['median']:.0f} [{st['q1']:.0f},{st['q3']:.0f}]  "
              f"max={st['max']}", flush=True)


if __name__ == "__main__":
    np.seterr(all="ignore")
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--seeds-small", type=int, default=50)
    p.add_argument("--seeds-sparse", type=int, default=30)
    p.add_argument("--seeds-real", type=int, default=20)
    args = p.parse_args()

    # small dense: all three methods
    mu, mask = single_cycle_instance(n=4, gap=0.6)
    run_instance("single K44", mu, mask, [PRACT, CERT, ACTION],
                 seeds=args.seeds_small, max_steps=60000)

    mu, mask = multi_cycle_trap_instance(n=6, gap_short=0.5, gap_long=2.0)
    run_instance("trap K66", mu, mask, [PRACT, CERT, ACTION],
                 seeds=args.seeds_small, max_steps=60000)

    # sparse n=8: ActionTaS infeasible (40320 matchings)
    mu, mask = sparse_bipartite_instance(n=8, p=0.5, gap=0.6, seed=7)
    run_instance("sparse n8", mu, mask, [PRACT, CERT],
                 seeds=args.seeds_sparse, max_steps=90000)

    # real-derived benchmarks from derived_instances/
    rev = np.load(os.path.join(DERIVED_DIR, "reviewer.npz"))
    run_instance("reviewer n40", rev["mu"], rev["mask"].astype(bool), [PRACT, CERT],
                 seeds=args.seeds_real, max_steps=60000)

    men = np.load(os.path.join(DERIVED_DIR, "mentor.npz"))
    run_instance("mentor n24", men["mu"], men["mask"].astype(bool), [PRACT, CERT],
                 seeds=args.seeds_real, max_steps=60000)

    print("\nALL DONE ->", OUT, flush=True)
