"""GPU-resident Greedy C dataset gen — batched JAX over N=32 envs.

JaxBlockBlastVecEnv reuse: pure JAX env step kernel + nested-vmap Greedy C
action selection. Tüm CPU sızıntılarını eler.

Kullanım:
    python -m src.scripts.gen_bc_dataset_jax --episodes 50000 --num-envs 32 --seed 42
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from src.utils.gpu_guard import enforce_gpu_or_abort  # noqa: E402

DEVICE = enforce_gpu_or_abort()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from src.env.encoding import NUM_ACTIONS  # noqa: E402
from src.env.jax_env import _build_piece_tensor  # noqa: E402
from src.env.jax_vec_wrapper import JaxBlockBlastVecEnv  # noqa: E402
from src.policies.greedy_c_jax import _make_select_action_fn  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=50000)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", default="configs/env_v11.yaml")
    parser.add_argument("--out", default=None)
    parser.add_argument("--initial-capacity", type=int, default=4_000_000)
    args = parser.parse_args()

    out_path = Path(args.out) if args.out else Path(f"data/bc_greedy_c_jax_{args.episodes}.npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"JAX device: {jax.devices()[0]}")

    # Build batched select_action (vmap over N envs, jit'li)
    pieces_path = "configs/pieces.yaml"
    piece_cells_pad = _build_piece_tensor(pieces_path)
    _, select_batched = _make_select_action_fn(piece_cells_pad)

    # JaxBlockBlastVecEnv reuse — N paralel env, GPU-resident
    env = JaxBlockBlastVecEnv(num_envs=args.num_envs, config_path=args.config, seed=args.seed)
    obs = env.reset()

    # Buffers — auto-grown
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

    # Episode tracking — her env için bir global ep_id
    ep_id_per_env = np.arange(args.num_envs, dtype=np.int32)
    next_ep_id = args.num_envs
    ep_lengths_dict: dict[int, int] = {int(eid): 0 for eid in ep_id_per_env}
    ep_complete = []  # (ep_id, length) tamamlananlar

    n = 0
    t0 = time.time()
    last_print = t0
    eps_done = 0
    iter_count = 0

    print(f"Generating {args.episodes} episodes with {args.num_envs} parallel envs...")
    while eps_done < args.episodes:
        # Read state from JAX env
        state = env._state
        # Batched select (GPU): boards (N, 8, 8), tray_idx (N, 3) → actions (N,)
        actions_jax = select_batched(state.boards, state.tray_idx)
        actions = np.asarray(actions_jax, dtype=np.int64)

        # Mevcut action_mask from env's cache
        masks = env._cached_mask_np.copy()

        # Pre-step: kayıt et (obs zaten elde, action seçildi)
        for i in range(args.num_envs):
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

            grid_buf[n] = obs["grid"][i]
            placements_buf[n] = obs["placements"][i]
            tray_buf[n] = obs["tray"][i]
            tray_shapes_buf[n] = obs["tray_shapes"][i]
            history_buf[n] = obs["history"][i]
            meta_buf[n] = obs["meta"][i]
            cp_buf[n] = obs["clear_pressure"][i]
            mask_buf[n] = masks[i]
            action_buf[n] = actions[i]
            epid_buf[n] = ep_id_per_env[i]
            ep_lengths_dict[int(ep_id_per_env[i])] += 1
            n += 1

        # Step
        env.step_async(actions)
        obs, _, dones, _ = env.step_wait()

        # Done env'leri yeni episode'a ata
        for i in range(args.num_envs):
            if dones[i]:
                old_eid = int(ep_id_per_env[i])
                ep_complete.append((old_eid, ep_lengths_dict.pop(old_eid)))
                eps_done += 1
                if eps_done >= args.episodes:
                    # Limit reached; geri kalan env'leri durdurmaya gerek yok,
                    # while loop bir sonraki iter'da çıkar.
                    break
                ep_id_per_env[i] = next_ep_id
                ep_lengths_dict[next_ep_id] = 0
                next_ep_id += 1

        iter_count += 1
        now = time.time()
        if now - last_print > 10.0:
            elapsed = now - t0
            ep_rate = eps_done / max(0.1, elapsed)
            step_rate = (iter_count * args.num_envs) / max(0.1, elapsed)
            eta = max(0, (args.episodes - eps_done) / max(0.1, ep_rate))
            print(
                f"eps {eps_done}/{args.episodes} | states={n:,} | "
                f"ep/s={ep_rate:.1f} step/s={step_rate:.0f} | "
                f"elapsed={elapsed:.0f}s eta={eta:.0f}s",
                flush=True,
            )
            last_print = now

    elapsed = time.time() - t0
    # In-flight episodes (henüz tamamlanmamış) atılır
    print(f"\nGenerated {eps_done} episodes, {n:,} states in {elapsed:.0f}s "
          f"({eps_done/elapsed:.1f} ep/s, {n/elapsed:.0f} step/s)")

    # Sadece tamamlanmış episode'lara ait state'leri tut
    completed_eids = set(eid for eid, _ in ep_complete)
    keep = np.array([int(e) in completed_eids for e in epid_buf[:n]], dtype=bool)
    n_keep = int(keep.sum())

    # Episode lengths in completion order — ep_id'ye göre sırala
    ep_complete.sort(key=lambda t: t[0])
    ep_lens = np.array([length for _, length in ep_complete], dtype=np.int32)
    print(f"Completed: {len(ep_complete)} ep, {n_keep:,} kept states")
    print(f"ep_len mean={ep_lens.mean():.1f} median={np.median(ep_lens):.0f} "
          f"max={ep_lens.max()}")

    # Re-map ep_id → contiguous 0..N-1
    eid_remap = {old: new for new, old in enumerate(eid for eid, _ in ep_complete)}
    new_epids = np.array([eid_remap[int(e)] for e in epid_buf[:n][keep]], dtype=np.int32)

    print(f"Saving to {out_path} (uncompressed npz, low memory peak)...")
    np.savez(
        out_path,
        grid=grid_buf[:n][keep],
        placements=placements_buf[:n][keep],
        tray=tray_buf[:n][keep],
        tray_shapes=tray_shapes_buf[:n][keep],
        history=history_buf[:n][keep],
        meta=meta_buf[:n][keep],
        clear_pressure=cp_buf[:n][keep],
        action_mask=mask_buf[:n][keep],
        action=action_buf[:n][keep],
        episode_id=new_epids,
        episode_length=ep_lens,
    )
    print(f"Saved. Size: {out_path.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
