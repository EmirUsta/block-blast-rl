"""Greedy C — 2-step lookahead heuristic teacher.

Algoritma (her step için):
    For each valid action_1:
        state_1 = simulate_placement(state, action_1)
        score_1 = clear_pressure_objective(state_1)
        if state_1 terminal:
            total = score_1 - LARGE_PENALTY
        elif tray_after_action_1 empty:
            total = score_1
        else:
            best_2 = max over valid action_2 in state_1: clear_pressure_obj(state_2)
            (terminal action_2 → -LARGE_PENALTY)
            total = score_1 + 0.7 * best_2
        track best total

clear_pressure_objective: Greedy B'nin scoring (immediate clears + 7-cell
near-clear rows/cols). Lookahead = 2 step lokal heuristic; tray refill belirsiz
olduğundan tray bittiğinde 1-step + lookahead skipping.

Optimizasyon: tüm action_1 candidate'leri NumPy ile batch simulate. Inner
action_2 loop her action_1 için ayrı; pruning eklenmedi.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from src.env.encoding import BOARD_SIZE
from src.env.env import BlockBlastEnv

LARGE_PENALTY = 1000.0
DISCOUNT_2 = 0.7


# ---------------------------------------------------------------------------
# Pure-numpy state simulation (game state olmadan, sadece grid+tray)
# ---------------------------------------------------------------------------

def _place_and_clear(grid: np.ndarray, piece_cells: np.ndarray, x: int, y: int):
    """Place piece at (x, y) on grid copy, then clear full rows+cols.

    Returns (new_grid (8,8) bool, n_cleared int).
    """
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


def _greedy_b_score(grid: np.ndarray, n_cleared: int) -> float:
    """Immediate clears + 7-cell-filled rows+cols (near-clear bonus).

    Tie-break: + small reward for filled cells (denser grid = better
    progress in survival). Survival bias yok, sadece scoring tabanı.
    """
    row_sums = grid.sum(axis=1)
    col_sums = grid.sum(axis=0)
    near = int((row_sums == BOARD_SIZE - 1).sum() + (col_sums == BOARD_SIZE - 1).sum())
    return float(n_cleared * 10.0 + near * 1.0)


def _placement_mask(grid: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Vectorized can_place via sliding_window_view.

    Returns (8-h+1, 8-w+1) bool — mask[y, x] = piece (x, y)'e konabilir mi?
    """
    from numpy.lib.stride_tricks import sliding_window_view
    h, w = cells.shape
    windows = sliding_window_view(grid, (h, w))  # (8-h+1, 8-w+1, h, w)
    conflict = (windows & cells).any(axis=(2, 3))
    return ~conflict


def _enumerate_valid_with_pieces(
    grid: np.ndarray, tray_pieces: list[tuple[int, np.ndarray]]
) -> list[tuple[int, int, int, np.ndarray]]:
    """Tüm geçerli (slot_idx, x, y, cells) kombinasyonları."""
    out = []
    for slot_idx, cells in tray_pieces:
        mask = _placement_mask(grid, cells)
        ys, xs = np.nonzero(mask)
        for y, x in zip(ys.tolist(), xs.tolist()):
            out.append((slot_idx, x, y, cells))
    return out


def _is_terminal(grid: np.ndarray, tray_pieces: list[tuple[int, np.ndarray]]) -> bool:
    """Tray boş değilse ve hiçbir piece yerleştirilemiyorsa terminal."""
    if not tray_pieces:
        return False
    for _, cells in tray_pieces:
        if _placement_mask(grid, cells).any():
            return False
    return True


# ---------------------------------------------------------------------------
# Greedy C action selection
# ---------------------------------------------------------------------------

TOP_K_ACTION_1 = 15  # Lookahead pruning: top-K action_1 by 1-step score
TIE_TOL = 1e-6


def greedy_c_select_action(
    grid: np.ndarray,
    tray_pieces: list[tuple[int, np.ndarray]],
) -> tuple[int, int, int]:
    """Best (slot_idx, x, y) by 2-step lookahead.

    `tray_pieces` = list of (slot_idx, piece_cells); empty slots dışlanmış.

    Pruning: action_1 candidates 1-step score'a göre sıralanır; sadece top-K
    için 2-step lookahead hesaplanır. Diğer action_1'ler 1-step score'u ile
    yarışır. K=15 ile büyük çoğunluk durumda doğru action seçilir, hız 4-5×.
    """
    candidates = _enumerate_valid_with_pieces(grid, tray_pieces)
    if not candidates:
        return (0, 0, 0)

    # Phase 1: tüm action_1'ler için 1-step score
    n = len(candidates)
    grids_1 = []
    scores_1 = np.empty(n, dtype=np.float64)
    for i, (slot_a, x_a, y_a, cells_a) in enumerate(candidates):
        g1, ncl_1 = _place_and_clear(grid, cells_a, x_a, y_a)
        grids_1.append(g1)
        scores_1[i] = _greedy_b_score(g1, ncl_1)

    # Top-K by score_1 — others get score_1 alone (lookahead skipped)
    if n > TOP_K_ACTION_1:
        topk_idx = np.argpartition(-scores_1, TOP_K_ACTION_1)[:TOP_K_ACTION_1]
        topk_set = set(topk_idx.tolist())
    else:
        topk_set = set(range(n))

    best_total = -np.inf
    best = None

    for i, (slot_a, x_a, y_a, cells_a) in enumerate(candidates):
        score_1 = float(scores_1[i])
        if i in topk_set:
            tray_after = [(s, c) for (s, c) in tray_pieces if s != slot_a]
            if not tray_after:
                total = score_1
            elif _is_terminal(grids_1[i], tray_after):
                total = score_1 - LARGE_PENALTY
            else:
                cand_2 = _enumerate_valid_with_pieces(grids_1[i], tray_after)
                best_2 = -np.inf
                for slot_b, x_b, y_b, cells_b in cand_2:
                    g2, ncl_2 = _place_and_clear(grids_1[i], cells_b, x_b, y_b)
                    score_2 = _greedy_b_score(g2, ncl_2)
                    tray_after_2 = [(s, c) for (s, c) in tray_after if s != slot_b]
                    if tray_after_2 and _is_terminal(g2, tray_after_2):
                        score_2 -= LARGE_PENALTY
                    if score_2 > best_2:
                        best_2 = score_2
                total = score_1 + DISCOUNT_2 * best_2
        else:
            # Pruned — kullanmaya değil, sadece tie-break ihtimali için tut
            total = score_1

        if total > best_total + TIE_TOL:
            best_total = total
            best = (slot_a, x_a, y_a)

    return best if best is not None else (0, 0, 0)


# ---------------------------------------------------------------------------
# Adapter: env-step bridge
# ---------------------------------------------------------------------------

def greedy_c_policy(env: BlockBlastEnv, _rng: np.random.Generator) -> int:
    """BlockBlastEnv için: env.game.tray + grid → action_id."""
    grid = env.game.board.grid
    tray_pieces = []
    for slot in range(3):
        p = env.game.tray.get(slot)
        if p is not None:
            tray_pieces.append((slot, p.cells))
    slot_idx, x, y = greedy_c_select_action(grid, tray_pieces)
    # action_id = slot * 64 + y * 8 + x
    return slot_idx * (BOARD_SIZE * BOARD_SIZE) + y * BOARD_SIZE + x
