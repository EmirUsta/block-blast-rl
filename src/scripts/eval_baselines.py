"""Ceiling baselines — random + 2 scripted greedy policies.

ÜÇ ardışık improvement ablation (v7 reward, v8 γ, v9 capacity) sonrası
v6b ep_len=22.6'nın gerçek tavanın neresinde olduğunu ölçer.

Policies:
  - random: action_mask uygulanır, valid action'lardan uniform sample
  - greedy_min_island: count_small_islands(post_step_grid, max_size=2)
    minimize eder (tehlikeli 1-2 cell ada sayısını azaltır)
  - greedy_max_lc_potential: post_step grid'de 7-cell dolu satır+sütun
    sayısını maximize eder (immediate clear öncelik)

Kullanım:
    python -m src.scripts.eval_baselines --episodes 1000 --seed 12345
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from src.env.encoding import (
    BOARD_SIZE,
    NUM_ACTIONS,
    TRAY_SIZE,
    count_small_islands,
    decode_action,
)
from src.env.env import BlockBlastEnv


# ---------- Policies ----------

def random_policy(env: BlockBlastEnv, rng: np.random.Generator) -> int:
    mask = env.action_masks()
    valid = np.flatnonzero(mask)
    return int(rng.choice(valid))


def _simulate_grid(
    grid: np.ndarray, piece_cells: np.ndarray, x: int, y: int
) -> tuple[np.ndarray, int]:
    """Place piece, then clear full rows+cols. Return (new_grid, n_cleared)."""
    h, w = piece_cells.shape
    g = grid.copy()
    g[y : y + h, x : x + w] |= piece_cells
    full_rows = np.all(g, axis=1)
    full_cols = np.all(g, axis=0)
    n = int(full_rows.sum() + full_cols.sum())
    if n > 0:
        m = np.zeros_like(g)
        m[full_rows, :] = True
        m[:, full_cols] = True
        g &= ~m
    return g, n


def _count_near_clear_lines(grid: np.ndarray) -> int:
    """7-cell-filled rows + cols (= "1 to clear")."""
    row_sums = grid.sum(axis=1)
    col_sums = grid.sum(axis=0)
    return int((row_sums == BOARD_SIZE - 1).sum() + (col_sums == BOARD_SIZE - 1).sum())


def _enumerate_valid(env: BlockBlastEnv) -> list[tuple[int, int, int, np.ndarray]]:
    """Valid action'ları ve piece_cells'lerini döndür."""
    mask = env.action_masks()
    out: list[tuple[int, int, int, np.ndarray]] = []
    for piece_idx in range(TRAY_SIZE):
        piece = env.game.tray.get(piece_idx)
        if piece is None:
            continue
        cells = piece.cells
        for y in range(BOARD_SIZE):
            for x in range(BOARD_SIZE):
                aid = piece_idx * (BOARD_SIZE * BOARD_SIZE) + y * BOARD_SIZE + x
                if mask[aid]:
                    out.append((aid, x, y, cells))
    return out


def greedy_min_island_policy(env: BlockBlastEnv, _rng: np.random.Generator) -> int:
    grid = env.game.board.grid
    candidates = _enumerate_valid(env)
    if not candidates:
        # Should be terminal; pick any to avoid crash (env will detect)
        return 0
    best_aid = candidates[0][0]
    best_score = None
    for aid, x, y, cells in candidates:
        new_grid, _ = _simulate_grid(grid, cells, x, y)
        small = count_small_islands(new_grid, max_size=2)
        score = (small,)  # tuple for tie-stability with first encountered
        if best_score is None or score < best_score:
            best_score = score
            best_aid = aid
    return int(best_aid)


def greedy_max_lc_potential_policy(env: BlockBlastEnv, _rng: np.random.Generator) -> int:
    grid = env.game.board.grid
    candidates = _enumerate_valid(env)
    if not candidates:
        return 0
    best_aid = candidates[0][0]
    best_score = None
    for aid, x, y, cells in candidates:
        new_grid, n_cleared = _simulate_grid(grid, cells, x, y)
        # Immediate clears + near-clears (7 dolu) — maximize
        near = _count_near_clear_lines(new_grid)
        # Sort: max immediate clears, then max near-clears
        score = (n_cleared, near)
        if best_score is None or score > best_score:
            best_score = score
            best_aid = aid
    return int(best_aid)


# ---------- Eval loop ----------

def run_policy(
    name: str,
    policy_fn,
    episodes: int,
    base_seed: int,
    config_path: str,
) -> dict:
    rng = np.random.default_rng(base_seed)  # for random policy only
    env = BlockBlastEnv(config_path=config_path, seed=base_seed)
    lengths: list[int] = []
    scores: list[int] = []
    cleared: list[int] = []
    t0 = time.time()
    for ep in range(episodes):
        env.reset(seed=base_seed + ep)
        done = False
        ep_len = 0
        ep_lines = 0
        while not done:
            action = policy_fn(env, rng)
            _, _, term, trunc, info = env.step(int(action))
            ep_len += 1
            ep_lines += int(info.get("cleared_lines", 0))
            done = term or trunc
        lengths.append(ep_len)
        scores.append(int(info.get("score", 0)))
        cleared.append(ep_lines)
    wall = time.time() - t0
    L = np.array(lengths)
    S = np.array(scores)
    C = np.array(cleared)
    return {
        "name": name,
        "episodes": episodes,
        "len_mean": float(L.mean()),
        "len_median": float(np.median(L)),
        "len_max": int(L.max()),
        "len_min": int(L.min()),
        "len_std": float(L.std()),
        "score_mean": float(S.mean()),
        "clears_mean": float(C.mean()),
        "wall_sec": float(wall),
    }


def fmt_row(label: str, r: dict | None) -> str:
    if r is None:
        return f"| {label:<22} | {'22.6':>11} | {'21':>6} | {'68':>3} | {'8.7':>5} | {'140.7':>10} |"
    return (
        f"| {label:<22} | {r['len_mean']:>11.1f} | {r['len_median']:>6.0f} | "
        f"{r['len_max']:>3d} | {r['len_std']:>5.2f} | {r['score_mean']:>10.1f} |"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--config", default="configs/env.yaml")
    args = parser.parse_args()

    print(f"\n=== Ceiling Baselines ({args.episodes} ep, seed={args.seed}) ===\n")

    results = []
    for name, fn in [
        ("Random (mask'li)", random_policy),
        ("Greedy A (min-island)", greedy_min_island_policy),
        ("Greedy B (max-LC-pot)", greedy_max_lc_potential_policy),
    ]:
        print(f"Running {name}...", flush=True)
        r = run_policy(name, fn, args.episodes, args.seed, args.config)
        print(f"  ep_len mean={r['len_mean']:.1f} median={r['len_median']:.0f} "
              f"max={r['len_max']} std={r['len_std']:.2f} "
              f"score={r['score_mean']:.1f} wall={r['wall_sec']:.1f}s")
        results.append(r)

    print("\n=== Comparison ===")
    sep = "+" + "-" * 24 + "+" + "-" * 13 + "+" + "-" * 8 + "+" + "-" * 5 + "+" + "-" * 7 + "+" + "-" * 12 + "+"
    print(sep)
    print(f"| {'Policy':<22} | {'ep_len mean':>11} | {'median':>6} | {'max':>3} | {'std':>5} | {'score mean':>10} |")
    print(sep)
    for r in results:
        print(fmt_row(r["name"], r))
    print(fmt_row("v6b_jax (champ)", None))
    print(sep)

    # Karar matrisi input
    greedy_best = max(results[1]["len_mean"], results[2]["len_mean"])
    headroom = (greedy_best - 22.6) / 22.6 * 100
    print(f"\nv6b vs greedy_best ratio: {greedy_best / 22.6:.3f} (headroom {headroom:+.1f}%)")
    if greedy_best >= 30:
        print("Karar matrisi: greedy ≥ 30 → %33+ headroom → connectivity maps obs enrichment")
    elif greedy_best >= 26:
        print("Karar matrisi: greedy 26-29 → %15-30 headroom → connectivity maps (lower confidence)")
    elif greedy_best >= 23:
        print("Karar matrisi: greedy 23-25 → %5-15 headroom → architecture refactor öncelik")
    else:
        print("Karar matrisi: greedy ≤ 22.6 → tavan vuruldu → pivot MCTS/curriculum")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
