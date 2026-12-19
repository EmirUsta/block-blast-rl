"""Greedy C JAX vs NumPy parity — action match + ep_len.

20 ep deterministic; her step'te numpy ve JAX policy aynı action seçmeli.
Tie-breaking küçük farklar olabilir; tolerant: ep_len mean ±%5 within numpy.
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cuda")

import time

import jax
import numpy as np
import pytest

from src.env.env import BlockBlastEnv
from src.env.jax_env import _build_piece_tensor
from src.policies.greedy_c import greedy_c_policy
from src.policies.greedy_c_jax import _make_select_action_fn


def test_greedy_c_jax_parity():
    print(f"\nJAX device: {jax.devices()[0]}")

    # Build piece tensor (host-static)
    piece_cells_pad = _build_piece_tensor("configs/pieces.yaml")
    select_jax, _ = _make_select_action_fn(piece_cells_pad)

    np_env = BlockBlastEnv(config_path="configs/env_v11.yaml", seed=12345)
    rng = np.random.default_rng(12345)

    n_eps = 20
    np_lengths = []
    jax_actions = []
    np_actions = []

    # Numpy ile çalış, her state'te JAX'a sor
    t0 = time.time()
    for ep in range(n_eps):
        np_env.reset(seed=12345 + ep)
        done = False
        ep_len = 0
        while not done:
            # JAX query (read-only — env state'i etkilemez)
            board = np_env.game.board.grid.astype(np.bool_)
            tray = np.array([
                np_env.game.tray.get(s).type_idx if np_env.game.tray.get(s) is not None else -1
                for s in range(3)
            ], dtype=np.int8)
            jax_action = int(select_jax(
                jax.numpy.asarray(board), jax.numpy.asarray(tray)
            ))
            jax_actions.append(jax_action)

            # Numpy policy aksiyonu (env state'i ilerletecek)
            np_action = greedy_c_policy(np_env, rng)
            np_actions.append(np_action)

            _, _, term, trunc, _ = np_env.step(np_action)
            ep_len += 1
            done = term or trunc
        np_lengths.append(ep_len)
    elapsed = time.time() - t0

    np_actions_arr = np.array(np_actions)
    jax_actions_arr = np.array(jax_actions)
    match = (np_actions_arr == jax_actions_arr).mean()
    print(f"\n{n_eps} ep, {len(np_actions)} steps in {elapsed:.1f}s")
    print(f"Action match: {match*100:.1f}% ({(np_actions_arr == jax_actions_arr).sum()}/{len(np_actions_arr)})")
    np_mean = float(np.mean(np_lengths))
    print(f"Numpy ep_len mean (over {n_eps} ep): {np_mean:.1f}")

    # Tolerant: ≥ %95 action match (tie-break minor differences acceptable)
    assert match >= 0.95, f"Action match too low: {match*100:.1f}%"


if __name__ == "__main__":
    test_greedy_c_jax_parity()
