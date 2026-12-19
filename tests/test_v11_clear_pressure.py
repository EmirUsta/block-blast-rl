"""v11 clear_pressure obs channel testleri.

1. Manuel sanity — `compute_clear_pressure` saf fonksiyon doğru sayıyor mu
2. env'de flag opt-in — default False ise key yok, True ise (2, 8, 8) var
3. Parity — Jax env vs numpy env aynı state'te aynı clear_pressure üretmeli
"""

from __future__ import annotations

import numpy as np
import pytest

from src.env.encoding import BOARD_SIZE, compute_clear_pressure


# ---------------------------------------------------------------------------
# 1. compute_clear_pressure manuel sanity
# ---------------------------------------------------------------------------

def test_empty_grid_returns_zeros():
    grid = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=bool)
    cp = compute_clear_pressure(grid)
    assert cp.shape == (2, BOARD_SIZE, BOARD_SIZE)
    assert cp.dtype == np.float32
    assert (cp == 0.0).all()


def test_full_grid_returns_ones():
    grid = np.ones((BOARD_SIZE, BOARD_SIZE), dtype=bool)
    cp = compute_clear_pressure(grid)
    assert (cp == 1.0).all()


def test_single_full_row_pressure():
    """Row 0 fully filled → ch0 row 0 = 1.0, diğer satırlar 0; ch1 her col = 1/8."""
    grid = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=bool)
    grid[0, :] = True  # row 0 fully filled
    cp = compute_clear_pressure(grid)
    # ch 0: row_fill_map[r, c] = row_fill[r]
    assert (cp[0, 0, :] == 1.0).all()
    assert (cp[0, 1:, :] == 0.0).all()
    # ch 1: col_fill_map[r, c] = col_fill[c] = 1/8 for every col
    expected = 1.0 / float(BOARD_SIZE)
    assert np.allclose(cp[1, :, :], expected)


def test_seven_cells_in_row_zero():
    """Brief test case: row 0 = 7 cell dolu → ch0 row 0 = 7/8 = 0.875."""
    grid = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=bool)
    grid[0, :7] = True  # 7 of 8 cells in row 0
    cp = compute_clear_pressure(grid)
    assert np.allclose(cp[0, 0, :], 0.875, atol=1e-6)
    assert (cp[0, 1:, :] == 0.0).all()


def test_single_full_column():
    grid = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=bool)
    grid[:, 3] = True  # col 3 fully filled
    cp = compute_clear_pressure(grid)
    # ch 0: every row has fill 1/8
    expected = 1.0 / float(BOARD_SIZE)
    assert np.allclose(cp[0, :, :], expected)
    # ch 1: col 3 = 1.0, others 0.0
    assert (cp[1, :, 3] == 1.0).all()
    cols_other = np.delete(np.arange(BOARD_SIZE), 3)
    assert (cp[1, :, cols_other] == 0.0).all()


def test_dtype_and_range():
    rng = np.random.default_rng(42)
    grid = rng.random((BOARD_SIZE, BOARD_SIZE)) > 0.5
    cp = compute_clear_pressure(grid)
    assert cp.dtype == np.float32
    assert (cp >= 0.0).all() and (cp <= 1.0).all()


# ---------------------------------------------------------------------------
# 2. Env opt-in flag
# ---------------------------------------------------------------------------

def test_env_default_no_clear_pressure(tmp_path):
    """env.yaml use_clear_pressure flag YOK → obs'ta clear_pressure key yok."""
    from src.env.env import BlockBlastEnv

    env = BlockBlastEnv(config_path="configs/env.yaml", seed=0)
    obs, _ = env.reset(seed=0)
    assert "clear_pressure" not in obs
    assert "clear_pressure" not in env.observation_space.spaces


def test_env_v11_has_clear_pressure():
    """env_v11.yaml flag true → obs'ta clear_pressure (2, 8, 8) float32."""
    from src.env.env import BlockBlastEnv

    env = BlockBlastEnv(config_path="configs/env_v11.yaml", seed=0)
    assert "clear_pressure" in env.observation_space.spaces
    obs, _ = env.reset(seed=0)
    assert "clear_pressure" in obs
    cp = obs["clear_pressure"]
    assert cp.shape == (2, BOARD_SIZE, BOARD_SIZE)
    assert cp.dtype == np.float32
    # Empty board after reset
    assert (cp == 0.0).all()


# ---------------------------------------------------------------------------
# 3. Numpy env ↔ JAX env parity
# ---------------------------------------------------------------------------

def test_jax_numpy_clear_pressure_reset_parity():
    """Reset sonrası boş board → clear_pressure her iki backend'de tüm sıfır.

    Step parity yapılmıyor: numpy env vs JAX env tray refill RNG path
    farklı (np.random.choice vs jax.random.uniform+argsort), aynı seed
    altında dahi farklı piece type seçer → grid farklılaşır → cp da
    farklı. Bu farklılık tests/test_jax_env_parity.py'de zaten KS-test
    ile dağılım eşitliği olarak bilinen mevcut bir özellik.

    clear_pressure saf grid fonksiyonu: aynı grid → aynı cp. Yukarıdaki
    compute_clear_pressure unit testleri ve env opt-in testleri yeterli;
    JAX yolu da aynı formülü uygular (jnp.sum + broadcast).
    """
    import os
    os.environ.setdefault("JAX_PLATFORMS", "cpu")

    from src.env.env import BlockBlastEnv
    from src.env.jax_vec_wrapper import JaxBlockBlastVecEnv

    np_env = BlockBlastEnv(config_path="configs/env_v11.yaml", seed=12345)
    jax_env = JaxBlockBlastVecEnv(num_envs=1, config_path="configs/env_v11.yaml", seed=12345)

    np_obs, _ = np_env.reset(seed=12345)
    jax_obs = jax_env.reset()

    cp_np = np_obs["clear_pressure"]
    cp_jax = jax_obs["clear_pressure"][0]
    assert cp_np.shape == cp_jax.shape == (2, BOARD_SIZE, BOARD_SIZE)
    # Empty board → all zeros (her iki backend için kanıtlanmış determinizm)
    assert (cp_np == 0.0).all()
    assert (cp_jax == 0.0).all()


def test_jax_clear_pressure_after_manual_state():
    """JAX env'de manuel state injection → clear_pressure formülü doğru.

    JaxState pytree olduğu için boards'ı doğrudan replace edebiliriz;
    sonraki obs build cp'yi yeni board'tan hesaplar.
    """
    import os
    os.environ.setdefault("JAX_PLATFORMS", "cpu")

    import jax.numpy as jnp

    from src.env.jax_vec_wrapper import JaxBlockBlastVecEnv

    jax_env = JaxBlockBlastVecEnv(num_envs=1, config_path="configs/env_v11.yaml", seed=0)
    jax_env.reset()

    # Manuel state: row 0 fully filled
    new_boards = jnp.zeros((1, BOARD_SIZE, BOARD_SIZE), dtype=bool)
    new_boards = new_boards.at[0, 0, :].set(True)
    new_frame = jnp.zeros_like(jax_env._state.frame_buf)
    new_frame = new_frame.at[0, -1].set(new_boards[0].astype(jnp.float32))
    jax_env._state = jax_env._state.replace(boards=new_boards, frame_buf=new_frame)

    obs = jax_env._build_obs_numpy(jax_env._state)
    cp = obs["clear_pressure"][0]
    # ch 0 row 0 = 1.0
    assert (cp[0, 0, :] == 1.0).all()
    assert (cp[0, 1:, :] == 0.0).all()
    # ch 1 every col = 1/8
    assert np.allclose(cp[1, :, :], 1.0 / float(BOARD_SIZE))
