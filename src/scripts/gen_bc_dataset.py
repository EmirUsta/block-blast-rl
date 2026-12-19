"""Phase 1: Greedy B trajectory dataset (BC için).

env_v11.yaml (clear_pressure obs aktif) + scripts/eval_baselines.py'deki
`greedy_max_lc_potential_policy` reuse eder. Episode boyunca her state'i,
action_mask'i ve seçilen action'ı kayıt eder. Sonunda compressed npz'ye yazar.

Çıktı: data/bc_greedy_b_<EP>.npz
  - grid: (N, 4, 8, 8) float32
  - placements: (N, 3, 8, 8) float32
  - tray: (N, 3, 31) float32
  - tray_shapes: (N, 3, 5, 5) float32
  - history: (N, 8) int64
  - meta: (N, 4) float32
  - clear_pressure: (N, 2, 8, 8) float32
  - action_mask: (N, 192) bool
  - action: (N,) int64
  - episode_id: (N,) int32
  - episode_length: (E,) int32  (per-episode lengths)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from src.env.encoding import NUM_ACTIONS
from src.env.env import BlockBlastEnv
from src.scripts.eval_baselines import greedy_max_lc_potential_policy


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", default="configs/env_v11.yaml")
    parser.add_argument("--out", default=None)
    parser.add_argument("--initial-capacity", type=int, default=2_000_000,
                        help="ndarray pre-alloc kapasitesi (auto growth)")
    args = parser.parse_args()

    out_path = Path(args.out) if args.out else Path(f"data/bc_greedy_b_{args.episodes}.npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    env = BlockBlastEnv(config_path=args.config, seed=args.seed)

    # Pre-allocate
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

    rng = np.random.default_rng(args.seed)
    n = 0
    t0 = time.time()
    last_print = t0

    for ep in range(args.episodes):
        obs, info = env.reset(seed=args.seed + ep)
        done = False
        ep_len = 0
        while not done:
            if n >= cap:
                # Resize 2× (rare)
                new_cap = cap * 2
                grid_buf = np.resize(grid_buf, (new_cap,) + grid_buf.shape[1:])
                placements_buf = np.resize(placements_buf, (new_cap,) + placements_buf.shape[1:])
                tray_buf = np.resize(tray_buf, (new_cap,) + tray_buf.shape[1:])
                tray_shapes_buf = np.resize(tray_shapes_buf, (new_cap,) + tray_shapes_buf.shape[1:])
                history_buf = np.resize(history_buf, (new_cap,) + history_buf.shape[1:])
                meta_buf = np.resize(meta_buf, (new_cap,) + meta_buf.shape[1:])
                cp_buf = np.resize(cp_buf, (new_cap,) + cp_buf.shape[1:])
                mask_buf = np.resize(mask_buf, (new_cap,) + mask_buf.shape[1:])
                action_buf = np.resize(action_buf, (new_cap,))
                epid_buf = np.resize(epid_buf, (new_cap,))
                cap = new_cap

            # Pre-action observation kaydı
            grid_buf[n] = obs["grid"]
            placements_buf[n] = obs["placements"]
            tray_buf[n] = obs["tray"]
            tray_shapes_buf[n] = obs["tray_shapes"]
            history_buf[n] = obs["history"]
            meta_buf[n] = obs["meta"]
            cp_buf[n] = obs["clear_pressure"]
            mask_buf[n] = info["action_mask"]
            epid_buf[n] = ep

            action = greedy_max_lc_potential_policy(env, rng)
            action_buf[n] = action

            obs, _, term, trunc, info = env.step(int(action))
            ep_len += 1
            n += 1
            done = term or trunc

        ep_lengths[ep] = ep_len

        now = time.time()
        if now - last_print > 10.0:
            elapsed = now - t0
            rate = (ep + 1) / elapsed
            eta = (args.episodes - (ep + 1)) / rate
            print(
                f"ep {ep+1}/{args.episodes} | states={n:,} | "
                f"avg_len={(n / (ep + 1)):.1f} | rate={rate:.0f} ep/s | "
                f"elapsed={elapsed:.0f}s | eta={eta:.0f}s",
                flush=True,
            )
            last_print = now

    elapsed = time.time() - t0
    print(f"\nGenerated {args.episodes} episodes, {n:,} states in {elapsed:.0f}s "
          f"({n/elapsed:.0f} states/s)")
    print(f"ep_len mean={ep_lengths.mean():.1f} median={np.median(ep_lengths):.0f} "
          f"max={ep_lengths.max()}")

    print(f"Saving to {out_path}...")
    np.savez_compressed(
        out_path,
        grid=grid_buf[:n],
        placements=placements_buf[:n],
        tray=tray_buf[:n],
        tray_shapes=tray_shapes_buf[:n],
        history=history_buf[:n],
        meta=meta_buf[:n],
        clear_pressure=cp_buf[:n],
        action_mask=mask_buf[:n],
        action=action_buf[:n],
        episode_id=epid_buf[:n],
        episode_length=ep_lengths,
    )
    print(f"Saved. Size on disk: {out_path.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
