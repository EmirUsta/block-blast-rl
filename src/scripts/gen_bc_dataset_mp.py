"""Multi-process Greedy C dataset generator.

Numpy Greedy C ~2.2 ep/s tek-thread. multiprocessing ile 8-12 worker
paralel — ~25 ep/s, 100K episode ~65 dk.

Her worker disjoint episode range: worker i [i*chunk, (i+1)*chunk),
seed = base_seed + ep_idx (deterministic her ep için).

Output: data/bc_greedy_c_mp_<EP>.npz (single npz, all workers merged).
"""

from __future__ import annotations

import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from src.env.encoding import NUM_ACTIONS


def _worker(args_tuple):
    """Pickleable worker: ep_start, ep_end, seed_base, config_path."""
    ep_start, ep_end, seed_base, config_path = args_tuple
    # Imports inside worker for fork safety
    from src.env.env import BlockBlastEnv
    from src.policies.greedy_c import greedy_c_policy

    env = BlockBlastEnv(config_path=config_path, seed=seed_base + ep_start)
    rng = np.random.default_rng(seed_base + ep_start)

    # Per-worker buffers (auto-grown)
    cap = max(1024, (ep_end - ep_start) * 80)  # ~80 step/ep avg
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

    n_eps = ep_end - ep_start
    ep_lengths = np.zeros(n_eps, dtype=np.int32)
    n = 0

    for ep_idx in range(n_eps):
        global_ep = ep_start + ep_idx
        obs, info = env.reset(seed=seed_base + global_ep)
        done = False
        ep_len = 0
        while not done:
            if n >= cap:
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

            grid_buf[n] = obs["grid"]
            placements_buf[n] = obs["placements"]
            tray_buf[n] = obs["tray"]
            tray_shapes_buf[n] = obs["tray_shapes"]
            history_buf[n] = obs["history"]
            meta_buf[n] = obs["meta"]
            cp_buf[n] = obs["clear_pressure"]
            mask_buf[n] = info["action_mask"]
            epid_buf[n] = global_ep

            action = greedy_c_policy(env, rng)
            action_buf[n] = action
            obs, _, term, trunc, info = env.step(int(action))
            ep_len += 1
            n += 1
            done = term or trunc

        ep_lengths[ep_idx] = ep_len

    return {
        "grid": grid_buf[:n],
        "placements": placements_buf[:n],
        "tray": tray_buf[:n],
        "tray_shapes": tray_shapes_buf[:n],
        "history": history_buf[:n],
        "meta": meta_buf[:n],
        "clear_pressure": cp_buf[:n],
        "action_mask": mask_buf[:n],
        "action": action_buf[:n],
        "episode_id": epid_buf[:n],
        "episode_length": ep_lengths,
        "ep_start": ep_start,
        "ep_end": ep_end,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100000)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", default="configs/env_v11.yaml")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    out_path = Path(args.out) if args.out else Path(f"data/bc_greedy_c_mp_{args.episodes}.npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    chunk = (args.episodes + args.workers - 1) // args.workers
    tasks = []
    for w in range(args.workers):
        start = w * chunk
        end = min(start + chunk, args.episodes)
        if start >= end:
            break
        tasks.append((start, end, args.seed, args.config))

    print(f"Spawning {len(tasks)} workers, ~{chunk} ep each, total {args.episodes}")
    t0 = time.time()
    with Pool(processes=len(tasks)) as pool:
        results = pool.map(_worker, tasks)
    elapsed = time.time() - t0
    print(f"All workers done in {elapsed:.0f}s ({elapsed/60:.1f} min)")

    print("Merging buffers...")
    keys = ["grid", "placements", "tray", "tray_shapes", "history", "meta",
            "clear_pressure", "action_mask", "action", "episode_id"]
    merged = {k: np.concatenate([r[k] for r in results], axis=0) for k in keys}
    merged["episode_length"] = np.concatenate([r["episode_length"] for r in results], axis=0)

    n_states = len(merged["action"])
    n_eps = len(merged["episode_length"])
    print(f"Total: {n_states:,} states, {n_eps} episodes, "
          f"avg ep_len={n_states/n_eps:.1f}")
    print(f"ep_len mean={merged['episode_length'].mean():.1f} "
          f"median={np.median(merged['episode_length']):.0f} "
          f"max={merged['episode_length'].max()}")

    print(f"Saving to {out_path} (compressing)...")
    np.savez_compressed(out_path, **merged)
    print(f"Saved. Size: {out_path.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
