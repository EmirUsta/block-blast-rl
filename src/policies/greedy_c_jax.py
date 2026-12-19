"""Greedy C JAX port — nested vmap 192×192, jit, GPU-resident.

Numpy Greedy C ile parity hedefli (Phase 2 gate). simulate_placement +
clear_pressure scoring + select_action — hepsi pure functional, jit'li.

State sözleşmesi (single env, batched outer):
    board: (8, 8) bool
    tray_idx: (3,) int (slot -1 = empty)
    piece_cells_pad: (NUM_PIECE_TYPES, 5, 5) bool — host-static argument

Tray refill burada YAPMAYIZ — numpy implementasyonu da yapmıyor (lookahead
sırasında env adımı yok). Layer-2'de tray empty ise score=0 (numpy ile
identical heuristic).
"""

from __future__ import annotations

from src.utils.gpu_guard import enforce_gpu_or_abort

enforce_gpu_or_abort()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax import lax  # noqa: E402

from src.env.encoding import BOARD_SIZE, MAX_PIECE_DIM, NUM_ACTIONS, TRAY_SIZE  # noqa: E402

LARGE_PENALTY = jnp.float32(1000.0)
DISCOUNT_2 = jnp.float32(0.7)


# ---------------------------------------------------------------------------
# Static gather grids (jax_env'den birebir)
# ---------------------------------------------------------------------------
_YY = jnp.arange(BOARD_SIZE)[:, None] + jnp.arange(MAX_PIECE_DIM)[None, :]  # (8, 5)
_XX = jnp.arange(BOARD_SIZE)[:, None] + jnp.arange(MAX_PIECE_DIM)[None, :]  # (8, 5)


def _place_clear(board: jnp.ndarray, cells: jnp.ndarray,
                 py: jnp.ndarray, px: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Place piece, then clear full rows+cols. Pure JAX.

    Args:
        board: (8, 8) bool — current grid
        cells: (5, 5) bool — piece footprint, padded
        py, px: scalars — placement origin (row, col)
    Returns:
        new_board: (8, 8) bool — post-place + post-clear
        n_cleared: scalar int32
    """
    pad_size = BOARD_SIZE + (MAX_PIECE_DIM - 1)  # 12
    pad = jnp.zeros((pad_size, pad_size), dtype=bool)
    pad = pad.at[:BOARD_SIZE, :BOARD_SIZE].set(board)
    region = lax.dynamic_slice(pad, (py, px), (MAX_PIECE_DIM, MAX_PIECE_DIM))
    pad = lax.dynamic_update_slice(pad, region | cells, (py, px))
    placed = pad[:BOARD_SIZE, :BOARD_SIZE]
    # Line clear
    full_rows = placed.all(axis=1)  # (8,)
    full_cols = placed.all(axis=0)  # (8,)
    clear_mask = full_rows[:, None] | full_cols[None, :]
    cleared = placed & ~clear_mask
    n_cleared = full_rows.sum() + full_cols.sum()
    return cleared, n_cleared.astype(jnp.int32)


def _action_mask_single(board: jnp.ndarray, tray_idx: jnp.ndarray,
                        piece_cells_pad: jnp.ndarray) -> jnp.ndarray:
    """Single-env action mask (192,) bool. board (8,8), tray_idx (3,) int."""
    pad_size = BOARD_SIZE + (MAX_PIECE_DIM - 1)
    pad = jnp.ones((pad_size, pad_size), dtype=bool)
    pad = pad.at[:BOARD_SIZE, :BOARD_SIZE].set(board)
    # windows: (8, 8, 5, 5)
    windows = pad[_YY[:, None, :, None], _XX[None, :, None, :]]
    safe_tray = jnp.where(tray_idx >= 0, tray_idx, 0).astype(jnp.int32)
    tray_pieces = piece_cells_pad[safe_tray]  # (3, 5, 5)
    # conflict (3, 8, 8): per-slot any-overlap
    conflict = (windows[None] & tray_pieces[:, None, None]).any(axis=(-1, -2))
    per_slot = ~conflict
    per_slot = per_slot & (tray_idx >= 0)[:, None, None]  # empty slot → all False
    return per_slot.reshape(NUM_ACTIONS)


def _decode_action(action: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """action_id → (slot, y, x). action = slot*64 + y*8 + x."""
    slot = action // (BOARD_SIZE * BOARD_SIZE)
    rem = action % (BOARD_SIZE * BOARD_SIZE)
    y = rem // BOARD_SIZE
    x = rem % BOARD_SIZE
    return slot, y, x


def _clear_pressure_score(board: jnp.ndarray, n_cleared: jnp.ndarray) -> jnp.ndarray:
    """Numpy Greedy C scoring birebir: n_cleared*10 + near_count.

    Numpy: `_greedy_b_score(grid, n_cleared)` →
        row_sums = grid.sum(axis=1); col_sums = grid.sum(axis=0)
        near = (row_sums == 7).sum() + (col_sums == 7).sum()
        return n_cleared * 10 + near
    """
    row_sums = board.sum(axis=-1)
    col_sums = board.sum(axis=-2)
    near = ((row_sums == BOARD_SIZE - 1).sum() +
            (col_sums == BOARD_SIZE - 1).sum())
    return n_cleared.astype(jnp.float32) * 10.0 + near.astype(jnp.float32)


def _simulate_one(board: jnp.ndarray, tray_idx: jnp.ndarray,
                  action: jnp.ndarray, piece_cells_pad: jnp.ndarray
                  ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Simulate single (action) on (board, tray). Returns (new_board, new_tray, n_cleared).

    Tray slot işaretlenir -1 (refill yok — greedy lookahead pure simulate).
    """
    slot, y, x = _decode_action(action)
    piece_type = tray_idx[slot]
    safe_pt = jnp.where(piece_type >= 0, piece_type, 0).astype(jnp.int32)
    cells = piece_cells_pad[safe_pt]  # (5, 5)
    new_board, n_cleared = _place_clear(board, cells, y.astype(jnp.int32), x.astype(jnp.int32))
    new_tray = tray_idx.at[slot].set(jnp.int8(-1))
    return new_board, new_tray, n_cleared


def _make_select_action_fn(piece_cells_pad: jnp.ndarray):
    """Factory: piece_cells_pad'i closure'a kapat, jit'lenmiş select fn döndür."""

    def select_action_single(board: jnp.ndarray, tray_idx: jnp.ndarray) -> jnp.ndarray:
        """2-step lookahead — nested vmap. board (8,8) bool, tray_idx (3,) int8.

        Returns: action_id scalar int.
        """
        action_mask = _action_mask_single(board, tray_idx, piece_cells_pad)  # (192,)

        def eval_action_2(state_1_board, state_1_tray, action_2):
            mask_a2 = action_mask_1[action_2]  # bool
            new_b, _, n_cl = _simulate_one(state_1_board, state_1_tray, action_2, piece_cells_pad)
            score_2 = _clear_pressure_score(new_b, n_cl)
            return jnp.where(mask_a2, score_2, -jnp.inf)

        def eval_action_1(action_1):
            mask_a1 = action_mask[action_1]
            board_1, tray_1, n_cl_1 = _simulate_one(board, tray_idx, action_1, piece_cells_pad)
            score_1 = _clear_pressure_score(board_1, n_cl_1)
            # action_mask_1 (192,) — nested closure'da action_mask_1 capture
            tray_empty_1 = (tray_1 == -1).all()
            mask_1 = _action_mask_single(board_1, tray_1, piece_cells_pad)
            # vmap over action_2 — closure-de mask_1
            def eval_a2(a2):
                new_b, _, n_cl = _simulate_one(board_1, tray_1, a2, piece_cells_pad)
                s2 = _clear_pressure_score(new_b, n_cl)
                return jnp.where(mask_1[a2], s2, -jnp.inf)
            scores_2 = jax.vmap(eval_a2)(jnp.arange(NUM_ACTIONS))
            best_2 = jnp.max(scores_2)
            best_2 = jnp.where(tray_empty_1, jnp.float32(0.0), best_2)
            total = score_1 + DISCOUNT_2 * best_2
            return jnp.where(mask_a1, total, -jnp.inf)

        total_scores = jax.vmap(eval_action_1)(jnp.arange(NUM_ACTIONS))
        return jnp.argmax(total_scores).astype(jnp.int32)

    # Batched: vmap over N parallel envs. boards (N,8,8) tray_idx (N,3) → actions (N,)
    select_action_batched = jax.jit(jax.vmap(select_action_single, in_axes=(0, 0)))
    select_action_jit = jax.jit(select_action_single)

    return select_action_jit, select_action_batched
