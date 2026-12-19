"""GammaAnnealCallback unit testleri.

Schedule, capping ve model.gamma + rollout_buffer.gamma senkronizasyonu
test edilir. SB3 model olmadan saf schedule çağrılabilir; model davranışı
basit bir mock ile doğrulanır.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from src.ai.callbacks import GammaAnnealCallback


def _make_cb(steps: int = 10_000_000) -> GammaAnnealCallback:
    return GammaAnnealCallback(gamma_start=0.99, gamma_end=0.997, anneal_steps=steps)


def test_schedule_t0_returns_start():
    cb = _make_cb()
    assert cb.schedule(0) == pytest.approx(0.99)


def test_schedule_half_returns_midpoint():
    cb = _make_cb()
    # 5M / 10M = 0.5 → 0.99 + 0.5 * 0.007 = 0.9935
    assert cb.schedule(5_000_000) == pytest.approx(0.9935, abs=1e-6)


def test_schedule_full_returns_end():
    cb = _make_cb()
    assert cb.schedule(10_000_000) == pytest.approx(0.997, abs=1e-9)


def test_schedule_overshoot_capped_at_end():
    cb = _make_cb()
    # 12M > 10M → progress capped at 1.0 → gamma_end
    assert cb.schedule(12_000_000) == pytest.approx(0.997, abs=1e-9)
    assert cb.schedule(10**12) == pytest.approx(0.997, abs=1e-9)


def test_schedule_zero_anneal_steps_returns_end():
    # Edge case: anneal_steps=0 (degenerate config) — instant jump to end
    cb = GammaAnnealCallback(gamma_start=0.99, gamma_end=0.997, anneal_steps=0)
    assert cb.schedule(0) == pytest.approx(0.997)
    assert cb.schedule(1000) == pytest.approx(0.997)


def test_schedule_smoke_one_percent():
    """100K / 10M = 0.01 progress sanity için kullanılan değer."""
    cb = _make_cb()
    expected = 0.99 + 0.01 * (0.997 - 0.99)  # = 0.99007
    assert cb.schedule(100_000) == pytest.approx(expected, abs=1e-6)


def test_apply_updates_model_and_buffer_gamma():
    """_apply hem model.gamma hem rollout_buffer.gamma'yı set eder."""
    cb = _make_cb()
    rb = SimpleNamespace(gamma=0.5)
    model = SimpleNamespace(gamma=0.5, rollout_buffer=rb)
    cb.model = model
    cb._apply(0.97)
    assert model.gamma == pytest.approx(0.97)
    assert rb.gamma == pytest.approx(0.97)


def test_apply_handles_missing_rollout_buffer():
    """Buffer henüz oluşmamışsa (training_start öncesi) sessiz no-op."""
    cb = _make_cb()
    model = SimpleNamespace(gamma=0.5)  # no rollout_buffer attr
    cb.model = model
    cb._apply(0.97)
    assert model.gamma == pytest.approx(0.97)


def test_apply_handles_none_rollout_buffer():
    cb = _make_cb()
    model = SimpleNamespace(gamma=0.5, rollout_buffer=None)
    cb.model = model
    cb._apply(0.97)
    assert model.gamma == pytest.approx(0.97)


class _FakeLogger:
    def __init__(self) -> None:
        self.records: dict[str, float] = {}

    def record(self, k: str, v: float) -> None:
        self.records[k] = float(v)


class _FakeModel:
    """SB3 BaseCallback `logger` property'si self.model.logger'ı okur."""

    def __init__(self) -> None:
        self.gamma = 0.99
        self.rollout_buffer = SimpleNamespace(gamma=0.99)
        self.logger = _FakeLogger()


def test_on_rollout_start_updates_and_logs():
    cb = _make_cb()
    cb.model = _FakeModel()

    # num_timesteps base attribute SB3 BaseCallback'te property olarak
    # çekilir; testte direkt attribute olarak set ediyoruz.
    cb.num_timesteps = 5_000_000
    cb._on_rollout_start()

    assert cb.model.gamma == pytest.approx(0.9935, abs=1e-6)
    assert cb.model.rollout_buffer.gamma == pytest.approx(0.9935, abs=1e-6)
    assert "rollout/gamma_current" in cb.model.logger.records
    assert cb.model.logger.records["rollout/gamma_current"] == pytest.approx(0.9935, abs=1e-6)


def test_on_training_start_initializes_gamma():
    cb = _make_cb()
    cb.model = _FakeModel()
    cb.num_timesteps = 0
    cb._on_training_start()
    assert cb.model.gamma == pytest.approx(0.99)
    assert cb.model.rollout_buffer.gamma == pytest.approx(0.99)


def test_on_step_returns_true():
    cb = _make_cb()
    assert cb._on_step() is True
