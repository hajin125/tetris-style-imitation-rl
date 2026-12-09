"""Step 2: 12-Thread Rust Rayon Extended 5-6 Ply CEM Evolution Warm-Started from G70.

Preserves `runs/rl_alien/numba_5ply_s2` untouched as the Before baseline and writes all
extended evolution checkpoints & metrics to `runs/rl_alien/rust_6ply_s2/`.

Schedule (100 extended generations: G71..G170):
  - Stage 1 (G71..G100, 30 gens): d=5, bw=32 (wide-beam 5-Ply refinement)
  - Stage 2 (G101..G150, 50 gens): d=6, bw=24 (full Current + Next 5 6-Ply lookahead!)
  - Stage 3 (G151..G170, 20 gens): d=6, bw=28 (high-beam 6-Ply final polish)

Every 20 generations (plus G70 warm-start baseline), runs a fixed external benchmark:
  - 16 matches each vs unseen `v29 (T=0.30)`, `Stage 2 BC v4 (T=0.20)`, `5han Twin (T=0.0)`
  - 12 fixed-seed Solo Season 2 Attack Efficiency Sprints (120 pieces)
Saves `best.json` (best fixed-benchmark model), `best_train.json`, and `last_mean.json`.
"""
import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from inference import load_model
from rl_algo.numba_search import FEATURE_NAMES_V2, N_FEATURES_V2
from rl_algo.rust_search import RustAlienAgent, rust_eval_population, rust_play_solo
from rl_env.tetrio_1v1 import Tetrio1v1Env
from v4_features import collate_v4_batch


@torch.inference_mode()
def run_fixed_benchmark(
    weights: np.ndarray,
    depth: int,
    beam_w: int,
    step_gamma: float,
    eval_opps: Dict[str, tuple],
    device: torch.device,
    n_matches: int = 16,
    n_solo: int = 12,
) -> dict:
    """Fixed-seed unseen 1v1 neural benchmark + fixed-seed Solo APP benchmark."""
    agent = RustAlienAgent(weights, depth=depth, beam_w=beam_w, step_gamma=step_gamma)
    solo_res = [
        rust_play_solo(weights, 770001 + s, depth=depth, beam_w=beam_w, step_gamma=step_gamma, max_pieces=120)
        for s in range(n_solo)
    ]
    out = {
        "depth": depth,
        "beam_w": beam_w,
        "solo_app": float(np.mean([r[0] for r in solo_res])),
        "solo_b2b": float(np.mean([r[1] for r in solo_res])),
        "solo_tsp_pct": float(np.mean([r[2] for r in solo_res])),
        "solo_mini_pct": float(np.mean([r[3] for r in solo_res])),
        "solo_quad_pct": float(np.mean([r[4] for r in solo_res])),
        "solo_holes": float(np.mean([r[5] for r in solo_res])),
    }
    for name, (model, temp) in eval_opps.items():
        wins, apps, vss, b2bs, holes = [], [], [], [], []
        for i in range(n_matches):
            seed = 980001 + i
            env = Tetrio1v1Env(max_pieces=260, agent_pps=3.5)
            obs, turn, info = env.reset(seed=seed, opp_kind="eval_opp", agent_pps=3.5, opp_pps=3.5)
            gen = torch.Generator(device="cpu").manual_seed(seed * 23 + 7)
            done = env.done
            while not done:
                if turn == 0:
                    act = agent.select_action_from_player(env.p0, rules=env._effective_rules(env.p0.next_time))
                else:
                    b = {k: v.to(device) for k, v in collate_v4_batch([obs]).items()}
                    lg = model(**b)["logits"][0]
                    if temp <= 0.0:
                        act = int(lg.argmax().item())
                    else:
                        probs = torch.softmax(lg / temp, dim=-1).cpu()
                        act = int(torch.multinomial(probs, 1, generator=gen).item())
                obs, _, done, turn, info = env.step_turn(act)
            wins.append(info["win"])
            apps.append(info["agent_app"])
            vss.append(info["agent_vs"])
            b2bs.append(info["agent_telemetry"]["max_b2b"])
            holes.append(info["agent_telemetry"]["mean_holes"])
        out[name] = {
            "wr": float(np.mean(wins)),
            "app": float(np.mean(apps)),
            "vs": float(np.mean(vss)),
            "max_b2b": float(np.mean(b2bs)),
            "holes": float(np.mean(holes)),
        }
    return out


def bench_composite_score(bm: dict) -> float:
    wr_avg = (bm["v29"]["wr"] + bm["BCv4"]["wr"] + bm["Twin"]["wr"]) / 3.0
    app_avg = (bm["v29"]["app"] + bm["BCv4"]["app"] + bm["Twin"]["app"]) / 3.0
    vs_avg = (bm["v29"]["vs"] + bm["BCv4"]["vs"] + bm["Twin"]["vs"]) / 3.0
    return 45.0 * wr_avg + 65.0 * app_avg + 40.0 * bm["solo_app"] + 0.10 * vs_avg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume-dir", default="runs/rl_alien/numba_5ply_s2")
    p.add_argument("--save-dir", default="runs/rl_alien/rust_6ply_s2")
    p.add_argument("--generations", type=int, default=100, help="Extended gens G71..G170")
    p.add_argument("--g-d5", type=int, default=30, help="Stage 1 gens at d=5 bw=32")
    p.add_argument("--g-d6-24", type=int, default=80, help="Cumulative gens through d=6 bw=24 (remaining at bw=28)")
    p.add_argument("--pop-size", type=int, default=36)
    p.add_argument("--matches-1v1", type=int, default=4)
    p.add_argument("--matches-solo", type=int, default=2)
    p.add_argument("--init-std", type=float, default=0.30)
    p.add_argument("--step-gamma", type=float, default=0.92)
    p.add_argument("--bench-interval", type=int, default=20)
    p.add_argument("--bench-matches", type=int, default=16)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    res_dir = Path(args.resume_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Load G70 Before checkpoints (read-only! numba_5ply_s2 stays 100% untouched)
    d_best = json.loads((res_dir / "best.json").read_text(encoding="utf-8"))
    d_mean = json.loads((res_dir / "last_mean.json").read_text(encoding="utf-8"))
    w_g70_best = np.ascontiguousarray(d_best["weights"], dtype=np.float32)
    w_g70_mean = np.ascontiguousarray(d_mean["weights"], dtype=np.float32)

    # Blend 50/50 of G70 best & G70 mean normalized to L2=5.0 as warm-start center; seed champion pool with both!
    mean = 0.5 * w_g70_best + 0.5 * w_g70_mean
    mn = float(np.linalg.norm(mean))
    if mn > 1e-6:
        mean = (mean * (5.0 / mn)).astype(np.float32)
    std = np.full(N_FEATURES_V2, args.init_std, dtype=np.float32)
    champ_pool: List[np.ndarray] = [w_g70_best.copy(), w_g70_mean.copy()]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_opps = {
        "v29": (load_model("runs/5han/v29/archive_pretrain_seed42/best.pt", device=device), 0.30),
        "BCv4": (load_model("runs/stage2_bc_v4/bc_v4_hybrid_opp232k/best.pt", device=device), 0.20),
        "Twin": (load_model("runs/rl_v4/v4_gail_dg_ppo_seed42/last.pt", device=device), 0.0),
    }

    gen_offset = 70
    history: List[dict] = []
    bench_history: List[dict] = []

    print(
        f"[RustAlienRL] Warm-Start from {res_dir} -> {save_dir} | "
        f"gens={args.generations} (G71..G{gen_offset+args.generations}: "
        f"d=5 bw=32 [1..{args.g_d5}], d=6 bw=24 [{args.g_d5+1}..{args.g_d6_24}], d=6 bw=28 [{args.g_d6_24+1}..{args.generations}])",
        flush=True,
    )

    # Baseline G70 fixed benchmark at d=5 bw=24 AND d=6 bw=24 for exact Before/After comparison!
    bm_g70_d5 = run_fixed_benchmark(w_g70_best, 5, 24, args.step_gamma, eval_opps, device, n_matches=args.bench_matches)
    bm_g70_d6 = run_fixed_benchmark(w_g70_best, 6, 24, args.step_gamma, eval_opps, device, n_matches=args.bench_matches)
    print(
        f"  >>> [G70 BASELINE d=5 bw=24] Solo={bm_g70_d5['solo_app']:.3f} | "
        f"vsV29={bm_g70_d5['v29']['wr']*100:5.1f}% ({bm_g70_d5['v29']['app']:.3f}) | "
        f"vsBCv4={bm_g70_d5['BCv4']['wr']*100:5.1f}% ({bm_g70_d5['BCv4']['app']:.3f}) | "
        f"vsTwin={bm_g70_d5['Twin']['wr']*100:5.1f}% ({bm_g70_d5['Twin']['app']:.3f}, VS={bm_g70_d5['Twin']['vs']:.1f})",
        flush=True,
    )
    print(
        f"  >>> [G70 BASELINE d=6 bw=24] Solo={bm_g70_d6['solo_app']:.3f} | "
        f"vsV29={bm_g70_d6['v29']['wr']*100:5.1f}% ({bm_g70_d6['v29']['app']:.3f}) | "
        f"vsBCv4={bm_g70_d6['BCv4']['wr']*100:5.1f}% ({bm_g70_d6['BCv4']['app']:.3f}) | "
        f"vsTwin={bm_g70_d6['Twin']['wr']*100:5.1f}% ({bm_g70_d6['Twin']['app']:.3f}, VS={bm_g70_d6['Twin']['vs']:.1f})",
        flush=True,
    )
    bench_history.append({"gen": 70, "tag": "G70_best_d5_bw24", **bm_g70_d5})
    bench_history.append({"gen": 70, "tag": "G70_best_d6_bw24", **bm_g70_d6})

    best_bench_score = bench_composite_score(bm_g70_d6)
    best_bench_w = w_g70_best.copy()
    best_train_score = -1e9
    RustAlienAgent(best_bench_w, depth=6, beam_w=24, step_gamma=args.step_gamma).save(
        save_dir / "best.json", meta={"gen": 70, "bench_score": best_bench_score, **bm_g70_d6}
    )

    t0_all = time.time()
    for lg in range(1, args.generations + 1):
        gen = gen_offset + lg
        t_g = time.time()
        frac = (lg - 1) / max(1, args.generations - 1)

        if lg <= args.g_d5:
            depth, bw = 5, 32
            c_depth, c_bw = 5, 32
        elif lg <= args.g_d6_24:
            depth, bw = 6, 24
            c_depth, c_bw = (5, 32) if lg <= args.g_d5 + 2 else (6, 24)
        else:
            depth, bw = 6, 28
            c_depth, c_bw = 6, 28

        # Mild exploration refresh when entering 6-Ply!
        if lg == args.g_d5 + 1:
            std = np.maximum(std, 0.25).astype(np.float32)
            best_train_score = -1e9

        pop_n = args.pop_size
        elite_k = max(8, int(pop_n * 0.25))
        pop_w = np.empty((pop_n, N_FEATURES_V2), dtype=np.float32)
        pop_w[0] = mean
        for i in range(1, pop_n):
            pop_w[i] = mean + std * rng.standard_normal(N_FEATURES_V2).astype(np.float32)

        champ_arr = np.ascontiguousarray(np.stack(champ_pool[-6:], axis=0), dtype=np.float32)
        m_seeds = np.array([args.seed * 10000 + gen * 100 + m for m in range(args.matches_1v1)], dtype=np.int64)
        s_seeds = np.array([args.seed * 20000 + gen * 100 + s for s in range(args.matches_solo)], dtype=np.int64)

        res = rust_eval_population(
            pop_w, champ_arr, m_seeds, s_seeds,
            depth, bw, c_depth, c_bw, args.step_gamma,
            max_pieces_1v1=160, max_pieces_solo=110,
        )

        order = np.argsort(-res[:, 0])
        elites = order[:elite_k]
        elite_ws = pop_w[elites]

        # Rank-weighted Noisy CEM update with constant L2=5.0 norm
        ranks = np.log(elite_k + 0.5) - np.log(np.arange(1, elite_k + 1))
        ranks = (ranks / ranks.sum()).astype(np.float32)
        new_mean = (elite_ws * ranks[:, None]).sum(axis=0)
        noise_floor = max(0.06, 0.26 * (1.0 - frac))
        new_std = np.sqrt(((elite_ws - new_mean[None, :]) ** 2 * ranks[:, None]).sum(axis=0) + noise_floor ** 2)
        mean = 0.68 * new_mean + 0.32 * mean
        mn = float(np.linalg.norm(mean))
        if mn > 1e-6:
            sc = 5.0 / mn
            mean = (mean * sc).astype(np.float32)
            new_std = new_std * min(sc, 1.35)
        std = np.clip(new_std, 0.06, 0.80).astype(np.float32)

        top1_i = int(order[0])
        top1_w = pop_w[top1_i].copy()
        t1 = res[top1_i]
        el_m = res[elites].mean(axis=0)

        # Update Self-Play Champion League every 4 generations
        if lg % 4 == 0 or lg in (args.g_d5, args.g_d6_24):
            champ_pool.append(top1_w.copy())
            if len(champ_pool) > 10:
                champ_pool.pop(0)

        if float(t1[0]) > best_train_score:
            best_train_score = float(t1[0])
            RustAlienAgent(top1_w, depth=depth, beam_w=bw, step_gamma=args.step_gamma).save(
                save_dir / "best_train.json",
                meta={
                    "gen": gen, "depth": depth, "bw": bw,
                    "top1_fit": float(t1[0]), "top1_wr": float(t1[1]),
                    "top1_app_1v1": float(t1[2]), "top1_app_solo": float(t1[3]),
                    "top1_vs": float(t1[4]), "top1_max_b2b": float(t1[5]),
                },
            )
        RustAlienAgent(mean, depth=depth, beam_w=bw, step_gamma=args.step_gamma).save(
            save_dir / "last_mean.json",
            meta={"gen": gen, "depth": depth, "bw": bw, "elite_app_1v1": float(el_m[2]), "elite_app_solo": float(el_m[3])},
        )

        dt = time.time() - t_g
        rec = {
            "gen": gen,
            "depth": depth,
            "bw": bw,
            "sec": dt,
            "top1_fit": float(t1[0]),
            "top1_wr": float(t1[1]),
            "top1_app_1v1": float(t1[2]),
            "top1_app_solo": float(t1[3]),
            "top1_vs": float(t1[4]),
            "top1_max_b2b": float(t1[5]),
            "elite_wr": float(el_m[1]),
            "elite_app_1v1": float(el_m[2]),
            "elite_app_solo": float(el_m[3]),
            "elite_vs": float(el_m[4]),
            "elite_max_b2b": float(el_m[5]),
            "elite_tspin_pct": float(el_m[6]),
            "elite_mini_pct": float(el_m[7]),
            "elite_quad_pct": float(el_m[8]),
            "elite_holes": float(el_m[9]),
            "std_mean": float(std.mean()),
        }

        print(
            f"[G{gen:03d}/{gen_offset+args.generations} d={depth} b={bw:2d}] ({(time.time()-t0_all)/60:4.1f}m, {dt:4.1f}s) "
            f"T1: WR={t1[1]*100:5.1f}% APP={t1[2]:.3f} Solo={t1[3]:.3f} VS={t1[4]:5.1f} B2B={t1[5]:4.1f} | "
            f"El: APP={el_m[2]:.3f}/{el_m[3]:.3f} VS={el_m[4]:5.1f} B2B={el_m[5]:4.1f} "
            f"TSp={el_m[6]:4.1f}% Mn={el_m[7]:4.1f}% Q={el_m[8]:4.1f}% H={el_m[9]:.2f} std={std.mean():.2f}",
            flush=True,
        )

        # Fixed unseen benchmark every bench_interval gens (and stage transitions / final gen)
        if lg in (args.g_d5, args.g_d6_24, args.generations) or (lg % args.bench_interval == 0):
            bm = run_fixed_benchmark(mean, depth, bw, args.step_gamma, eval_opps, device, n_matches=args.bench_matches)
            bscore = bench_composite_score(bm)
            rec["fixed_bench"] = bm
            rec["bench_score"] = bscore
            bench_history.append({"gen": gen, "tag": f"G{gen}_mean_d{depth}_bw{bw}", "bench_score": bscore, **bm})
            print(
                f"  >>> [FIXED BENCH G{gen:03d} d={depth} bw={bw}] score={bscore:.2f} Solo={bm['solo_app']:.3f} | "
                f"vsV29={bm['v29']['wr']*100:5.1f}% ({bm['v29']['app']:.3f}) | "
                f"vsBCv4={bm['BCv4']['wr']*100:5.1f}% ({bm['BCv4']['app']:.3f}) | "
                f"vsTwin={bm['Twin']['wr']*100:5.1f}% ({bm['Twin']['app']:.3f}, VS={bm['Twin']['vs']:.1f})",
                flush=True,
            )
            if bscore > best_bench_score:
                best_bench_score = bscore
                best_bench_w = mean.copy()
                RustAlienAgent(best_bench_w, depth=depth, beam_w=bw, step_gamma=args.step_gamma).save(
                    save_dir / "best.json",
                    meta={"gen": gen, "depth": depth, "bw": bw, "bench_score": bscore, **bm},
                )
                print(f"  >>> [NEW BEST BENCH] score={bscore:.2f} -> {save_dir / 'best.json'}", flush=True)

        history.append(rec)
        (save_dir / "metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        (save_dir / "bench_history.json").write_text(json.dumps(bench_history, indent=2), encoding="utf-8")

    # Also test best.json at d=6 bw=32 final polish check!
    bm_final = run_fixed_benchmark(best_bench_w, 6, 32, args.step_gamma, eval_opps, device, n_matches=args.bench_matches)
    print(
        f"\n  >>> [FINAL BEST @ d=6 bw=32] Solo={bm_final['solo_app']:.3f} | "
        f"vsV29={bm_final['v29']['wr']*100:5.1f}% ({bm_final['v29']['app']:.3f}) | "
        f"vsBCv4={bm_final['BCv4']['wr']*100:5.1f}% ({bm_final['BCv4']['app']:.3f}) | "
        f"vsTwin={bm_final['Twin']['wr']*100:5.1f}% ({bm_final['Twin']['app']:.3f}, VS={bm_final['Twin']['vs']:.1f})",
        flush=True,
    )
    print("\n[RustAlienRL] Top Final Learned Weights:", flush=True)
    for k, v in sorted(zip(FEATURE_NAMES_V2, best_bench_w.tolist()), key=lambda kv: abs(kv[1]), reverse=True)[:16]:
        print(f"  {k:22s}: {v:+.3f}", flush=True)
    print(f"[RustAlienRL] ALL DONE in {(time.time()-t0_all)/60:.1f} min -> {save_dir / 'best.json'}", flush=True)


if __name__ == "__main__":
    main()
