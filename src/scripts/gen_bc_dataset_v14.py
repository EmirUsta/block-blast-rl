"""v14 BC dataset — Greedy C (2-step lookahead) trajectory generator.

v12 gen_bc_dataset.py'den fork; sadece policy farkı (Greedy C vs Greedy B).
v11 obs schema (clear_pressure dahil).

Kullanım:
    python -m src.scripts.gen_bc_dataset_v14 --episodes 5000 --seed 42
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from src.env.encoding import NUM_ACTIONS
from src.env.env import BlockBlastEnv
from src.policies.greedy_c import greedy_c_policy


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", default="configs/env_v11.yaml")
    parser.add_argument("--out", default=None)
    parser.add_argument("--initial-capacity", type=int, default=500_000)
    args = parser.parse_args()

    out_path = Path(args.out) if args.out else Path(f"data/bc_greedy_c_{args.episodes}.npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    env = BlockBlastEnv(config_path=args.config, seed=args.seed)
    rng = np.random.default_rng(args.seed)

    cap = args.initial_capacity
    grid_buf = np.zeros((cap, 4, 8, 8), dtype=np.float32)
    placements_buf = np.zeros((cap, 3, 8, 8), dtype=np.float32)
    tray_buf = np.zeros((cap, 3, 31), dtype=np.float32)
    tray_shapes_buf = np.zeros((cap, 3, 5, 5), dtype=np.float32)
    history_buf = np.zeros((cap, 8), dtype=np.int64)
    meta_buf = np.zeros((cap, 4), dtype=np.float32)
    cp_buf = np.zeros((cap, 2, 8, 8), dtype=np.float32)
    mask_buf = np.zeros((cap, NUM_ACTIONS), dtype=bool)
    action_buf = np.zeros(cap, dtype=np.int64)
    epid_buf = np.zeros(cap, dtype=np.int32)

    ep_lengths = np.zeros(args.episodes, dtype=np.int32)
    n = 0
    t0 = time.time()
    last_print = t0

    for ep in range(args.episodes):
        obs, info = env.reset(seed=args.seed + ep)
        done = False
        ep_len = 0
        while not done:
            if n >= cap:
                new_cap = cap * 2
                for buf_name in ("grid_buf", "placements_buf", "tray_buf",
                                 "tray_shapes_buf", "history_buf", "meta_buf",
                                 "cp_buf", "mask_buf", "action_buf", "epid_buf"):
                    arr = locals()[buf_name]
                    locals()[buf_name] = np.resize(arr, (new_cap,) + arr.shape[1:])
                cap = new_cap

            grid_buf[n] = obs["grid"]
            placements_buf[n] = obs["placements"]
            tray_buf[n] = obs["tray"]
            tray_shapes_buf[n] = obs["tray_shapes"]
            history_buf[n] = obs["history"]
            meta_buf[n] = obs["meta"]
            cp_buf[n] = obs["clear_pressure"]
            mask_buf[n] = info["action_mask"]
            epid_buf[n] = ep

            action = greedy_c_policy(env, rng)
            action_buf[n] = action

            obs, _, term, trunc, info = env.step(int(action))
            ep_len += 1
            n += 1
            done = term or trunc

        ep_lengths[ep] = ep_len

        now = time.time()
        if now - last_print > 30.0:
            elapsed = now - t0
            rate = (ep + 1) / elapsed
            eta = (args.episodes - (ep + 1)) / rate
            print(
                f"ep {ep+1}/{args.episodes} | states={n:,} | "
                f"avg_len={(n / (ep + 1)):.1f} | rate={rate:.2f} ep/s | "
                f"elapsed={elapsed:.0f}s | eta={eta:.0f}s",
                flush=True,
            )
            last_print = now

    elapsed = time.time() - t0
    print(f"\nGenerated {args.episodes} ep, {n:,} states in {elapsed:.0f}s "
          f"({n/elapsed:.0f} states/s)")
    print(f"ep_len mean={ep_lengths.mean():.1f} median={np.median(ep_lengths):.0f} "
          f"max={ep_lengths.max()}")

    print(f"Saving to {out_path}...")
    np.savez_compressed(
        out_path,
        grid=grid_buf[:n], placements=placements_buf[:n], tray=tray_buf[:n],
        tray_shapes=tray_shapes_buf[:n], history=history_buf[:n], meta=meta_buf[:n],
        clear_pressure=cp_buf[:n], action_mask=mask_buf[:n], action=action_buf[:n],
        episode_id=epid_buf[:n], episode_length=ep_lengths,
    )
    print(f"Saved. Size: {out_path.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
