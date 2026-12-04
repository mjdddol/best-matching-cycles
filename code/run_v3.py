"""Full experiment sweep for v3.

Produces JSON files in results_v3/ and figures in figs_v3/.

Experiments:
  E1 — gap scan on K_{4,4} single-cycle, all 5 algorithms
  E2 — delta scaling on K_{4,4} single-cycle
  E3 — multi-cycle disjoint K_{4,4}
  E4 — irrelevant uncertain edges K_{4,4}
  E5 — multi-cycle TRAP K_{6,6} (paper's novelty experiment)
  E6 — long-binding-cycle K_{6,6} cycle_len=6
  E7 — sparse bipartite n=8, p=0.5
  E8 — n-scaling: K_{5,5}, K_{6,6}, K_{8,8} on fixed single-cycle instance
  E9 — T*_action vs T*_cyc empirical equality scatter on 60 random instances
  E10 — allocation convergence on K_{4,4} single-cycle for CSTS, Uniform, EdgeUniform
"""

import argparse
import json
import os
import time
import numpy as np

from csts import (
    CSTSAgent, ActionTaSAgent, CombLUCBAgent,
    UniformMatchingAgent, EdgeUniformAgent, BipartiteMatchingEnv
)
from oracles import (
    enumerate_directed_cycles, enumerate_matchings, enumerate_directed_cycles_on,
    compute_Tstar_cyc, compute_Tstar_action,
)
from instances import (
    single_cycle_instance, multi_cycle_disjoint_instance,
    multi_cycle_trap_instance, long_cycle_instance,
    irrelevant_uncertain_edges_instance, sparse_bipartite_instance,
    random_dense_instance,
)


ALGOS_FULL = {
    "CSTS": CSTSAgent,
    "ActionTaS": ActionTaSAgent,
    "CombLUCB": CombLUCBAgent,
    "Uniform": UniformMatchingAgent,
    "EdgeUniform": EdgeUniformAgent,
}

ALGOS_NO_ACTION = {
    "CSTS": CSTSAgent,
    "Uniform": UniformMatchingAgent,
    "EdgeUniform": EdgeUniformAgent,
}


def single_trial(agent_cls, mu, delta, sigma, seed, max_steps, mask=None,
                 record_allocation=False, allocation_q_star=None, agent_kwargs=None):
    if agent_kwargs is None:
        agent_kwargs = {}
    n = mu.shape[0]
    env = BipartiteMatchingEnv(mu, mask=mask, sigma=sigma, seed=seed)
    agent = agent_cls(n, delta, mask=mask, sigma=sigma, max_steps=max_steps,
                     seed=seed,
                     record_allocation=record_allocation,
                     allocation_q_star=allocation_q_star,
                     **agent_kwargs)
    t0 = time.time()
    tau, recommended = agent.run(env)
    runtime = time.time() - t0
    opt = env.opt_matching()
    correct = bool(all(recommended[i] == opt[i] for i in range(n)))
    out = {"tau": int(tau), "correct": correct, "runtime": float(runtime)}
    if record_allocation:
        out["alloc_log"] = list(agent.allocation_log)
    return out


def sweep(name, mu, delta, mask, max_steps, seeds, algos, out_path,
          extra=None, record_allocation_for=None):
    n = mu.shape[0]
    cycles = enumerate_directed_cycles(n) if mask is None else \
        enumerate_directed_cycles_on(n, {(i, j) for i in range(n) for j in range(n)
                                          if i != j and mask[i, j]})
    Tcyc, q_cyc = compute_Tstar_cyc(mu, cycles, mask=mask)
    # T*_action only if matchings tractable
    if n <= 6:
        ms = enumerate_matchings(n)
        if mask is not None:
            ms = [M for M in ms if all(mask[i, M[i]] for i in range(n))]
        Tact, q_act = compute_Tstar_action(mu, ms, mask=mask)
    else:
        Tact = None
        q_act = None
    print(f"[{name}] n={n} delta={delta} cycles={len(cycles)} "
          f"T*_cyc={Tcyc:.3f} T*_act={Tact if Tact is None else f'{Tact:.3f}'}",
          flush=True)

    results = {}
    for alg_name, alg_cls in algos.items():
        rs = []
        rec_alloc = (record_allocation_for is not None and alg_name in record_allocation_for)
        for s in range(seeds):
            res = single_trial(
                alg_cls, mu, delta, sigma=1.0, seed=s, max_steps=max_steps,
                mask=mask, record_allocation=rec_alloc,
                allocation_q_star=(q_cyc if rec_alloc else None),
            )
            rs.append(res)
        taus = [r["tau"] for r in rs]
        errs = sum(1 for r in rs if not r["correct"])
        rts = [r["runtime"] for r in rs]
        print(f"  {alg_name:11s} tau={np.mean(taus):7.1f} +/- {np.std(taus)/np.sqrt(seeds):5.1f}  "
              f"errors={errs}/{seeds}  runtime_mean={np.mean(rts):.2f}s", flush=True)
        results[alg_name] = rs

    out = {
        "name": name, "n": n, "delta": delta,
        "Tstar_cyc": float(Tcyc),
        "Tstar_action": (None if Tact is None else float(Tact)),
        "q_cyc": q_cyc.tolist() if q_cyc is not None else None,
        "q_action": q_act.tolist() if q_act is not None else None,
        "n_cycles": len(cycles),
        "max_steps": max_steps,
        "seeds": seeds,
        "mu": mu.tolist(),
        "mask": (None if mask is None else mask.tolist()),
        "results": results,
        "extra": extra or {},
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"  -> saved {out_path}", flush=True)
    return out


# ---------------- Experiments -----------------

def E1_gap_scan(outdir, seeds=10):
    print("\n=== E1: gap scan K_{4,4} ===", flush=True)
    deltas = []
    res_all = {}
    gaps = [0.4, 0.6, 0.8, 1.0]
    for g in gaps:
        mu, _ = single_cycle_instance(n=4, gap=g)
        res_all[str(g)] = sweep(
            f"E1_gap{g}", mu, delta=0.05, mask=None, max_steps=15000,
            seeds=seeds, algos=ALGOS_FULL,
            out_path=os.path.join(outdir, f"e1_gap_{g}.json"),
            extra={"gap": g})
    summary = {"gaps": gaps, "delta": 0.05, "seeds": seeds,
               "per_gap_files": {str(g): f"e1_gap_{g}.json" for g in gaps}}
    with open(os.path.join(outdir, "e1_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


def E2_delta_scaling(outdir, seeds=8):
    print("\n=== E2: delta scaling K_{4,4} single-cycle gap=0.6 ===", flush=True)
    mu, _ = single_cycle_instance(n=4, gap=0.6)
    deltas = [0.2, 0.1, 0.05, 0.02, 0.01]
    for d in deltas:
        sweep(f"E2_d{d}", mu, delta=d, mask=None, max_steps=25000,
              seeds=seeds, algos=ALGOS_FULL,
              out_path=os.path.join(outdir, f"e2_delta_{d}.json"),
              extra={"delta": d})
    summary = {"deltas": deltas, "seeds": seeds,
               "per_delta_files": {str(d): f"e2_delta_{d}.json" for d in deltas}}
    with open(os.path.join(outdir, "e2_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


def E3_multi_cycle_disjoint(outdir, seeds=10):
    print("\n=== E3: multi-cycle disjoint K_{4,4} ===", flush=True)
    mu, _ = multi_cycle_disjoint_instance(n=4, cycle_gap=0.6)
    sweep("E3_multi", mu, delta=0.05, mask=None, max_steps=20000,
          seeds=seeds, algos=ALGOS_FULL,
          out_path=os.path.join(outdir, "e3_multi.json"))


def E4_uncertain_edges(outdir, seeds=10):
    print("\n=== E4: irrelevant uncertain edges K_{4,4} ===", flush=True)
    mu, _ = irrelevant_uncertain_edges_instance(n=4, cycle_gap=0.6, seed=42)
    sweep("E4_irrel", mu, delta=0.05, mask=None, max_steps=25000,
          seeds=seeds, algos=ALGOS_FULL,
          out_path=os.path.join(outdir, "e4_irrelevant.json"))


def E5_multi_cycle_trap(outdir, seeds=10):
    print("\n=== E5: multi-cycle TRAP K_{6,6} ===", flush=True)
    mu, _ = multi_cycle_trap_instance(n=6, gap_short=0.5, gap_long=2.0)
    sweep("E5_trap", mu, delta=0.05, mask=None, max_steps=25000,
          seeds=seeds, algos=ALGOS_FULL,
          out_path=os.path.join(outdir, "e5_trap.json"))


def E6_long_cycle(outdir, seeds=10):
    print("\n=== E6: long binding cycle K_{6,6} length 6 ===", flush=True)
    mu, _ = long_cycle_instance(n=6, cycle_len=6, gap=1.5)
    sweep("E6_long", mu, delta=0.05, mask=None, max_steps=25000,
          seeds=seeds, algos=ALGOS_FULL,
          out_path=os.path.join(outdir, "e6_long_cycle.json"))


def E7_sparse(outdir, seeds=8):
    print("\n=== E7: sparse bipartite n=8 p=0.5 ===", flush=True)
    mu, mask = sparse_bipartite_instance(n=8, p=0.5, gap=0.6, seed=7)
    # n=8: too many matchings for ActionTaS/CombLUCB (40k). Use no-action subset.
    sweep("E7_sparse", mu, delta=0.05, mask=mask, max_steps=30000,
          seeds=seeds, algos=ALGOS_NO_ACTION,
          out_path=os.path.join(outdir, "e7_sparse.json"))


def E8_n_scaling(outdir, seeds=8):
    print("\n=== E8: n-scaling on single-cycle instance ===", flush=True)
    for n in [5, 6, 8]:
        mu, _ = single_cycle_instance(n=n, gap=0.6)
        algos = ALGOS_NO_ACTION if n >= 7 else ALGOS_FULL
        sweep(f"E8_n{n}", mu, delta=0.05, mask=None,
              max_steps=20000 if n <= 6 else 35000,
              seeds=seeds, algos=algos,
              out_path=os.path.join(outdir, f"e8_n{n}.json"),
              extra={"n": n})


def E9_theory_scatter(outdir, num_instances=40, n=4, seed_base=100):
    """Empirical T*_action == T*_cyc on random instances."""
    print(f"\n=== E9: theory scatter on {num_instances} random K_{{{n},{n}}} ===",
          flush=True)
    cycles = enumerate_directed_cycles(n)
    ms = enumerate_matchings(n)
    data = []
    for k in range(num_instances):
        mu, _ = random_dense_instance(n=n, scale=0.5, seed=seed_base + k)
        Tc, _ = compute_Tstar_cyc(mu, cycles)
        Ta, _ = compute_Tstar_action(mu, ms)
        data.append({"seed": seed_base + k, "Tcyc": float(Tc), "Tact": float(Ta)})
        if k % 5 == 0:
            print(f"  seed={seed_base+k}: T*_cyc={Tc:.3f} T*_act={Ta:.3f} ratio={Ta/Tc:.5f}",
                  flush=True)
    out = {"n": n, "num_instances": num_instances, "scatter": data}
    with open(os.path.join(outdir, "e9_theory_scatter.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"  -> saved e9_theory_scatter.json", flush=True)


def E10_allocation_convergence(outdir, seeds=4):
    """Track ||N(t)/t - q*_cyc||_1 over time for CSTS vs baselines."""
    print("\n=== E10: allocation convergence K_{4,4} ===", flush=True)
    mu, _ = single_cycle_instance(n=4, gap=0.6)
    sweep("E10_alloc", mu, delta=0.001, mask=None,
          max_steps=12000, seeds=seeds, algos=ALGOS_NO_ACTION,
          out_path=os.path.join(outdir, "e10_allocation.json"),
          record_allocation_for=["CSTS", "Uniform", "EdgeUniform"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default="results_v3")
    parser.add_argument("--which", nargs="+", default=["all"])
    parser.add_argument("--seeds", type=int, default=None,
                        help="Override seed count for all experiments.")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    seeds_override = args.seeds
    def _s(default):
        return seeds_override if seeds_override is not None else default

    plans = {
        "E1": lambda: E1_gap_scan(args.outdir, seeds=_s(10)),
        "E2": lambda: E2_delta_scaling(args.outdir, seeds=_s(8)),
        "E3": lambda: E3_multi_cycle_disjoint(args.outdir, seeds=_s(10)),
        "E4": lambda: E4_uncertain_edges(args.outdir, seeds=_s(10)),
        "E5": lambda: E5_multi_cycle_trap(args.outdir, seeds=_s(10)),
        "E6": lambda: E6_long_cycle(args.outdir, seeds=_s(10)),
        "E7": lambda: E7_sparse(args.outdir, seeds=_s(8)),
        "E8": lambda: E8_n_scaling(args.outdir, seeds=_s(8)),
        "E9": lambda: E9_theory_scatter(args.outdir, num_instances=40, n=4),
        "E10": lambda: E10_allocation_convergence(args.outdir, seeds=_s(4)),
    }

    if args.which == ["all"]:
        targets = list(plans.keys())
    else:
        targets = args.which
    for t in targets:
        plans[t]()
    print("\n=== ALL DONE ===")


if __name__ == "__main__":
    main()
