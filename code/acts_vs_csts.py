"""ACTS vs full CSTS on real-derived instances (reviewer/mentor/movielens/bidding).

Two complementary parts, both on the CURRENT released instances:

(A) Offline certificate compression (the ACTS proposal principle = column
    generation). Starting from a single cycle, repeatedly (i) solve the game
    restricted to the current active set, (ii) find the most-violated cycle over
    the FULL class at that allocation, (iii) add it if new; stop when the worst
    full cycle is already active. At convergence the restricted optimum equals
    the full-game optimum (column-generation certificate). We report the final
    active-set size |A| and the objective ratio
        min_{C in full} phi_C(q_A) / max_q min_{C in full} phi_C(q),
    i.e. ACTS's small-support allocation evaluated on the entire cycle class.
    This connects Theorem 7 (a <= dim+1 certificate exists) to Algorithm 2
    (the active-set search finds it).

(B) Online ACTS vs full CSTS. Both run to termination, 20 seeds, game_iter=400,
    seeds passed to env and agent (reproducible). We report tau, correctness,
    wall-clock, and the max / terminal active-set size over each run.

Separation here is exact brute force (correctness verification); the polynomial
Dinkelbach oracle of the main paper is a drop-in replacement.
"""

import argparse
import json
import os
import time

import numpy as np

from csts import (CSTSAgent, ACTSAgent, BipartiteMatchingEnv,
                  best_matching_masked)
from oracles import (solve_cycle_game_vec, build_cycle_incidence,
                     project_to_polytope)
from phase12_goldstandard_review import goldstandard_instance
from phase6_mentor_matching import mentor_instance
from phase7_movielens_assignment import movielens_instance
from phase11_paper_bidding import paper_bidding_instance

HERE = os.path.dirname(os.path.abspath(__file__))


def full_phi(mu_rel, q_rel, S, A):
    """Per-cycle phi_C(q) over the class encoded by (S, A); same convention as
    solve_cycle_game_vec: delta=S.mu, V=A.(1/q), phi=max(delta,0)^2/(2V)."""
    muf = mu_rel.reshape(-1)
    deltas = S.dot(muf)
    dpos2 = np.maximum(deltas, 0.0) ** 2
    active = deltas > 0
    invq = (1.0 / np.maximum(q_rel, 1e-12)).reshape(-1)
    V = A.dot(invq)
    return np.where(active, dpos2 / (2.0 * np.maximum(V, 1e-12)), np.inf)


def offline_column_generation(mu, mask, agent_for_frame, ref_iter=2000,
                              inner_iter=1000, max_outer=200):
    """Reproduce the full-game optimum by active-set (column) generation using
    the agent's own cycle frame (so cycles align with the online ACTS run)."""
    n = mu.shape[0]
    col = np.array(best_matching_masked(mu, mask), dtype=int)
    cycles_full = agent_for_frame._cycles_in_mhat_frame(col)
    mu_rel = mu[:, col]
    mask_rel = mask[:, col]
    S_full, A_full = build_cycle_incidence(cycles_full, n)

    # Full-game optimum.
    q_full = solve_cycle_game_vec(mu_rel, cycles_full, S_full, A_full,
                                  mask=mask_rel, n_iter=ref_iter)
    obj_full = float(full_phi(mu_rel, q_full, S_full, A_full).min())

    # Column generation from a single seeded cycle.
    q = project_to_polytope(mask_rel.astype(float), mask_rel)
    active_idx = []
    trace = []
    for _ in range(max_outer):
        phi = full_phi(mu_rel, q, S_full, A_full)
        k = int(np.argmin(phi))
        if k in active_idx:
            break                      # worst full cycle already active -> optimal
        active_idx.append(k)
        A_cyc = [cycles_full[i] for i in active_idx]
        S_a, A_a = build_cycle_incidence(A_cyc, n)
        q = solve_cycle_game_vec(mu_rel, A_cyc, S_a, A_a, mask=mask_rel,
                                 n_iter=inner_iter)
        obj_now = float(full_phi(mu_rel, q, S_full, A_full).min())
        trace.append({"active": len(active_idx),
                      "ratio_on_full": obj_now / obj_full if obj_full > 0 else None})
    final_obj = float(full_phi(mu_rel, q, S_full, A_full).min())
    return {
        "n_cycles": len(cycles_full),
        "obj_full": obj_full,
        "active_size_at_convergence": len(active_idx),
        "objective_ratio": final_obj / obj_full if obj_full > 0 else None,
        "trace": trace,
    }


def online_compare(mu, mask, delta=0.05, seeds=20, cap=200000, game_iter=400):
    n = mu.shape[0]
    Mstar = np.array(best_matching_masked(mu, mask), dtype=int)
    rows = []
    for seed in range(seeds):
        env = BipartiteMatchingEnv(mu, mask=mask, sigma=1.0, seed=seed)
        csts = CSTSAgent(n, delta, mask=mask, sigma=1.0, max_steps=cap,
                         seed=seed, game_iter=game_iter)
        t0 = time.time()
        tau_c, rec_c = csts.run(env)
        wc_c = time.time() - t0
        ok_c = bool(all(int(rec_c[i]) == int(Mstar[i]) for i in range(n)))

        env2 = BipartiteMatchingEnv(mu, mask=mask, sigma=1.0, seed=seed)
        acts = ACTSAgent(n, delta, mask=mask, sigma=1.0, max_steps=cap,
                         seed=seed, game_iter=game_iter, game_period=10)
        t0 = time.time()
        tau_a, rec_a = acts.run(env2)
        wc_a = time.time() - t0
        ok_a = bool(all(int(rec_a[i]) == int(Mstar[i]) for i in range(n)))

        max_active = max((k for _, k in acts.active_history), default=0)
        rows.append({"seed": seed, "tau_csts": int(tau_c), "ok_csts": ok_c,
                     "wall_csts": wc_c, "tau_acts": int(tau_a), "ok_acts": ok_a,
                     "wall_acts": wc_a, "max_active": int(max_active),
                     "terminal_active": int(len(acts.active))})
    def ms(key):
        v = np.array([r[key] for r in rows], float)
        return float(v.mean()), float(v.std(ddof=1) / len(v) ** 0.5)
    return {
        "seeds": seeds,
        "tau_csts": ms("tau_csts"), "tau_acts": ms("tau_acts"),
        "wall_csts": ms("wall_csts"), "wall_acts": ms("wall_acts"),
        "correct_csts": sum(r["ok_csts"] for r in rows),
        "correct_acts": sum(r["ok_acts"] for r in rows),
        "max_active_over_seeds": max(r["max_active"] for r in rows),
        "terminal_active_sizes": sorted(set(r["terminal_active"] for r in rows)),
        "rows": rows,
    }


def load_instances(which):
    inst = {}
    if which in ("all", "reviewer"):
        pred = os.path.join(HERE, "data_external",
                            "goldstandard-reviewer-paper-match", "predictions",
                            "spector2_all_d_20_4_ta_max.json")
        inst["reviewer"] = goldstandard_instance(pred, n=40, top_k=2)[:2]
    if which in ("all", "mentor"):
        inst["mentor"] = mentor_instance(
            os.path.join(HERE, "data", "mentor_mentee_Data.xlsx"),
            n=24, top_k=3, scenario=3)[:2]
    if which in ("all", "movielens"):
        inst["movielens"] = movielens_instance(
            os.path.join(HERE, "data", "movielens", "ml-latest-small",
                         "ratings.csv"), n=60, top_k=2, pool=250)[:2]
    if which in ("all", "bidding"):
        inst["bidding"] = paper_bidding_instance(
            os.path.join(HERE, "data_external", "malicious_bidding_dataset"),
            n=28, top_k=2)[:2]
    return inst


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--outdir", default="results_certified")
    p.add_argument("--which", default="all")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--game_iter", type=int, default=400)
    args = p.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    out = {}
    for name, (mu, mask) in load_instances(args.which).items():
        n = mu.shape[0]
        frame_agent = ACTSAgent(n, 0.05, mask=mask, sigma=1.0, seed=0)
        print(f"\n===== {name} (n={n}) =====", flush=True)
        colgen = offline_column_generation(mu, mask, frame_agent)
        print(f"[A offline] |C|={colgen['n_cycles']}  "
              f"certificate |A|={colgen['active_size_at_convergence']}  "
              f"objective ratio={colgen['objective_ratio']:.4f}", flush=True)
        online = online_compare(mu, mask, seeds=args.seeds,
                                game_iter=args.game_iter)
        print(f"[B online]  CSTS tau={online['tau_csts'][0]:.0f}+/-{online['tau_csts'][1]:.0f} "
              f"correct={online['correct_csts']}/{args.seeds} | "
              f"ACTS tau={online['tau_acts'][0]:.0f}+/-{online['tau_acts'][1]:.0f} "
              f"correct={online['correct_acts']}/{args.seeds}  "
              f"max_active={online['max_active_over_seeds']}  "
              f"terminal_active={online['terminal_active_sizes']}", flush=True)
        out[name] = {"n": n, "offline": colgen, "online": online}
        json.dump(out, open(os.path.join(args.outdir, "acts_vs_csts.json"), "w"),
                  indent=2)
    print("\nsaved", os.path.join(args.outdir, "acts_vs_csts.json"))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
