"""Bilinen eval sonuçlarını eval_results/<run>.json olarak yazar.

Standart şema (dashboard ile uyumlu):
{
  "run_name": str,
  "category": "rl"|"bc"|"hybrid"|"baseline",
  "eval_seed": 12345,
  "n_episodes": 1000,
  "ep_len_mean": float,
  "ep_len_median": float|None,
  "ep_len_max": int|None,
  "ep_len_min": int|None,
  "ep_len_std": float|None,
  "score_mean": float|None,
  "clears_per_ep_mean": float|None,
  "clears_per_move": float|None,
  "metadata": {...}
}
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path("eval_results")
OUT.mkdir(parents=True, exist_ok=True)


# (run_name, category, ep_len_mean, median, max, min, std, score, clears_ep, clears_mv, meta)
RECORDS = [
    # Baselines
    ("baselines_random", "baseline", 12.6, 11, 37, None, None, 56.8, None, None,
     {"policy": "uniform_from_action_mask"}),
    ("baselines_greedy_a", "baseline", 20.2, 18, 67, None, None, 126.0, None, None,
     {"policy": "min_count_small_islands"}),
    ("baselines_greedy_b", "baseline", 42.7, 38, 179, None, None, 318.3, None, None,
     {"policy": "max_line_clear_potential_1step"}),
    ("baselines_greedy_c", "baseline", 75.3, 62, 458, 8, 52.5, 604.9, 30.81, 0.4093,
     {"policy": "max_line_clear_potential_2step", "wallclock_seconds": 446}),
    # RL
    ("v6b_jax_512x64", "rl", 22.6, 21, 68, 8, 8.7, 140.7, 5.28, 0.2338,
     {"champion": True, "wallclock_seconds": 896}),
    ("v7_v5reward", "rl", 21.1, 20, 59, 8, None, 128.5, 4.64, 0.2202,
     {"reward_change": "line_clear_table soft"}),
    ("v8_gamma_anneal", "rl", 22.6, 22, 61, 8, None, 141.2, 5.30, 0.2342,
     {"change": "gamma 0.99->0.997 linear anneal 10M"}),
    ("v9_capacity", "rl", 21.7, 20, 61, 8, None, 133.4, 4.92, 0.2261,
     {"change": "features_dim 256->384 + net_arch [128,128]"}),
    ("v11_clear_pressure", "rl", 22.6, 20, 52, 8, None, 141.1, 5.29, 0.2339,
     {"change": "clear_pressure (2,8,8) obs channel"}),
    # Hybrid (BC + PPO)
    ("v12_bc_only", "bc", 27.0, 24, 80, 8, None, 181.1, 7.69, 0.2851,
     {"teacher": "greedy_b", "dataset_size": 30000, "loss": "single_ce"}),
    ("v12_bc_ppo", "hybrid", 22.0, 20, 71, 8, None, 136.5, 5.07, 0.2300,
     {"finetune": "ppo_lr_1.5e-4_kl_0.015"}),
    ("v13_bc_value_only", "bc", 25.2, 23, 85, 8, None, 166.2, 6.79, 0.2693,
     {"teacher": "greedy_b", "dataset_size": 30000, "loss": "ce_plus_value_mse_beta_0.05"}),
    ("v13_bc_value_ppo", "hybrid", 24.8, 23, 92, 8, None, 161.5, 6.55, 0.2645,
     {"finetune": "bc_anchored_ppo_kl_lambda_0.1"}),
    ("v14_bc", "bc", 25.7, 23, 89, 5, None, 170.5, 7.10, 0.2762,
     {"teacher": "greedy_c_2step", "dataset_size": 5000, "loss": "single_ce"}),
]


def main() -> int:
    n = 0
    for r in RECORDS:
        run_name, category, ep_len, med, mx, mn, std, score, c_ep, c_mv, meta = r
        rec = {
            "run_name": run_name,
            "category": category,
            "eval_seed": 12345,
            "n_episodes": 1000,
            "ep_len_mean": float(ep_len),
            "ep_len_median": med,
            "ep_len_max": mx,
            "ep_len_min": mn,
            "ep_len_std": std,
            "score_mean": score,
            "clears_per_ep_mean": c_ep,
            "clears_per_move": c_mv,
            "metadata": meta,
        }
        out = OUT / f"{run_name}.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=2, ensure_ascii=False)
        n += 1
    print(f"Populated {n} eval_results/*.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
