"""Greedy C 1000-ep deterministic eval.

Karşılaştırma: Random, Greedy A, Greedy B (mevcut sonuçlar) + Greedy C.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from src.env.env import BlockBlastEnv
from src.policies.greedy_c import greedy_c_policy


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--config", default="configs/env_v11.yaml")
    args = parser.parse_args()

    print(f"\n=== Greedy C 1000-ep eval (seed={args.seed}) ===\n")

    env = BlockBlastEnv(config_path=args.config, seed=args.seed)
    rng = np.random.default_rng(args.seed)

    lengths, scores, clears = [], [], []
    t0 = time.time()
    last_print = t0
    for ep in range(args.episodes):
        env.reset(seed=args.seed + ep)
        done = False
        ep_len = 0
        ep_lines = 0
        while not done:
            a = greedy_c_policy(env, rng)
            _, _, term, trunc, info = env.step(int(a))
            ep_len += 1
            ep_lines += int(info.get("cleared_lines", 0))
            done = term or trunc
        lengths.append(ep_len)
        scores.append(int(info.get("score", 0)))
        clears.append(ep_lines)

        now = time.time()
        if now - last_print > 30.0:
            elapsed = now - t0
            rate = (ep + 1) / elapsed
            eta = (args.episodes - (ep + 1)) / rate
            print(
                f"ep {ep+1}/{args.episodes} | "
                f"avg_len={(sum(lengths) / (ep + 1)):.1f} | "
                f"rate={rate:.2f} ep/s | eta={eta:.0f}s",
                flush=True,
            )
            last_print = now

    L = np.array(lengths); S = np.array(scores); C = np.array(clears)
    elapsed = time.time() - t0
    print(f"\n=== Greedy C ({args.episodes} ep, {elapsed:.0f}s) ===")
    print(f"length      | mean={L.mean():.1f} median={np.median(L):.0f} "
          f"max={L.max()} min={L.min()} std={L.std():.2f}")
    print(f"score       | mean={S.mean():.1f} median={np.median(S):.0f} max={S.max()}")
    print(f"clears/ep   | mean={C.mean():.2f} median={np.median(C):.0f} max={C.max()}")
    print(f"clears/move | global={C.sum() / max(1, L.sum()):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
