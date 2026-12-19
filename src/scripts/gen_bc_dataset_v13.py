"""v13 dataset enrichment: mevcut Greedy B dataset'ine Monte Carlo returns
ekler. v6b reward formülü deterministic (+1/step, -10/terminal) + episode_id
+ episode_length kullanılarak post-process.

Kullanım:
    python -m src.scripts.gen_bc_dataset_v13 \
        --in data/bc_greedy_b_30000.npz \
        --out data/bc_greedy_b_30000_v13.npz \
        --gamma 0.99 --r-step 1.0 --r-terminal -10.0
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np


def compute_mc_returns(
    episode_id: np.ndarray,
    episode_length: np.ndarray,
    gamma: float,
    r_step: float,
    r_terminal: float,
) -> np.ndarray:
    """MC returns G_t = Σ γ^(k-t) r_k for each state, episode-internal.

    Reward formula (v6b/v11): per-step +r_step (default +1.0); episode son
    step'inde +r_step + r_terminal (game_over). Truncation tartışmalı; biz
    truncation = terminal varsayıyoruz (Greedy B 5000 step'lik max'a hiç
    çıkmıyor — ortalama 42, max 249).
    """
    n = len(episode_id)
    returns = np.zeros(n, dtype=np.float32)
    # Episode boundaries: tek geçişte
    prev_g = 0.0
    prev_eid = int(episode_id[-1]) - 1
    for i in range(n - 1, -1, -1):
        eid = int(episode_id[i])
        if eid != prev_eid:
            # Yeni episode (sondan başlıyoruz)
            prev_g = 0.0
            prev_eid = eid
        # Bu state'in reward'ı: terminal step ise r_step + r_terminal, değilse r_step
        # Episode'un son state'i: bu state'ten sonra step atılınca terminal olur.
        # Reward placement: env'de terminal step'in reward'ı r_step (placement) + r_terminal.
        # Bu state'ten sonra atılan action'ın reward'ı = bu (s, a)'dan sonra geliyor.
        # Sondan-başa: G_i = r_i + γ * G_{i+1} (G_T = 0)
        # Episode son state için (i = ep_end - 1): r = r_step + r_terminal
        # Diğer state'ler için: r = r_step
        is_last_in_ep = (i == n - 1) or (int(episode_id[i + 1]) != eid)
        r = r_step + (r_terminal if is_last_in_ep else 0.0)
        prev_g = r + gamma * prev_g
        returns[i] = prev_g
    return returns


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_path", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--r-step", type=float, default=1.0)
    parser.add_argument("--r-terminal", type=float, default=-10.0)
    args = parser.parse_args()

    in_path = Path(args.in_path)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading {in_path}...")
    t0 = time.time()
    data = dict(np.load(in_path))
    print(f"Loaded {len(data['action']):,} states in {time.time()-t0:.1f}s")

    print(f"Computing MC returns (γ={args.gamma}, r_step={args.r_step}, "
          f"r_terminal={args.r_terminal})...")
    t0 = time.time()
    returns = compute_mc_returns(
        data["episode_id"],
        data["episode_length"],
        args.gamma,
        args.r_step,
        args.r_terminal,
    )
    print(f"  computed in {time.time()-t0:.1f}s")
    print(f"  G_t mean={returns.mean():.2f} median={np.median(returns):.2f} "
          f"min={returns.min():.2f} max={returns.max():.2f} std={returns.std():.2f}")

    # Sanity: G[0] of each episode ≈ episode reward sum (with γ)
    eps = int(data["episode_id"].max()) + 1
    rng = np.random.default_rng(0)
    sample_eps = rng.choice(eps, size=min(5, eps), replace=False)
    print("\nSpot check on 5 episodes:")
    for ep in sample_eps:
        idx = np.flatnonzero(data["episode_id"] == ep)
        ep_len = len(idx)
        # Manuel: sum γ^k * r_k
        rewards = np.full(ep_len, args.r_step, dtype=np.float64)
        rewards[-1] += args.r_terminal
        gammas = args.gamma ** np.arange(ep_len)
        manual_g0 = float(np.sum(gammas * rewards))
        saved_g0 = float(returns[idx[0]])
        print(f"  ep {ep}: len={ep_len}  manual_G0={manual_g0:+.4f}  saved_G0={saved_g0:+.4f}  "
              f"diff={abs(manual_g0 - saved_g0):.6f}")

    print(f"\nSaving to {out_path}...")
    data["mc_return"] = returns
    np.savez_compressed(out_path, **data)
    print(f"Saved. Size: {out_path.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
