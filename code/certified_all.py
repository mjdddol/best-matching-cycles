"""Certified vs practical boundary on all representative instances, high seed count.

For each representative instance we run, under identical allocation logic:
  - CSTS-practical : union-bound practical boundary beta_op (main tables)
  - CSTS-certified : self-normalized certified boundary beta_SN (Theorem 4 guarantee)
  - Action TaS     : action-level Track-and-Stop (where enumeration is feasible)

Reports mean +/- SEM and median [IQR] over many seeds, plus per-seed taus and
correctness. Every number is measured; nothing is fabricated. Provenance JSON is
written incrementally to results_certified/certified_all.json.
"""
import sys, os, json
import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "verification"))

from csts import CSTSAgent, ActionTaSAgent, BipartiteMatchingEnv
from instances import (single_cycle_instance, multi_cycle_trap_instance,
                       sparse_bipartite_instance)
from certified_beta_run import CSTSAgentSN
from phase12_goldstandard_review import goldstandard_instance
from phase6_mentor_matching import mentor_instance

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

    # real benchmarks: ActionTaS infeasible
    pred = os.path.join(HERE, "data_external",
                        "goldstandard-reviewer-paper-match", "predictions",
                        "spector2_all_d_20_4_ta_max.json")
    mu, mask, _, _ = goldstandard_instance(pred, n=40, top_k=2)
    run_instance("reviewer n40", mu, mask, [PRACT, CERT],
                 seeds=args.seeds_real, max_steps=60000)

    mentor_path = os.path.join(HERE, "data", "mentor_mentee_Data.xlsx")
    mu, mask, _, _ = mentor_instance(mentor_path, n=24, top_k=3, scenario=3)
    run_instance("mentor n24", mu, mask, [PRACT, CERT],
                 seeds=args.seeds_real, max_steps=60000)

    print("\nALL DONE ->", OUT, flush=True)
