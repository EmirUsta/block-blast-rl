"""gpu_guard tests."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def test_enforce_gpu_or_abort_passes_with_gpu():
    """Şu sistemde GPU var; enforce_gpu_or_abort sessiz başarılı."""
    # Subprocess (yeni interpreter) ile çağır — module-level imports'u izole et
    code = (
        "from src.utils.gpu_guard import enforce_gpu_or_abort; "
        "d = enforce_gpu_or_abort(); "
        "print('ok', d)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, cwd=str(Path(__file__).resolve().parents[1]),
    )
    assert result.returncode == 0, f"failed: {result.stderr}"
    assert "[gpu_guard] OK" in result.stdout
    assert "cuda" in result.stdout.lower()


def test_enforce_overrides_misset_jax_platforms():
    """Kullanıcı yanlışlıkla JAX_PLATFORMS=cpu set etmiş olsa bile guard cuda'ya
    geri çevirir (FALLBACK_OK yokken hard override)."""
    code = (
        "import os; os.environ['JAX_PLATFORMS'] = 'cpu'; "
        "os.environ.pop('FALLBACK_OK', None); "
        "from src.utils.gpu_guard import enforce_gpu_or_abort; "
        "d = enforce_gpu_or_abort(); print('device:', d)"
    )
    env = os.environ.copy()
    env.pop("FALLBACK_OK", None)
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, cwd=str(Path(__file__).resolve().parents[1]), env=env,
    )
    assert result.returncode == 0, f"failed: {result.stderr}"
    # Guard cuda'yı zorladı, default device cuda olmalı
    assert "cuda" in result.stdout.lower(), (
        f"expected cuda override, got: {result.stdout}, {result.stderr}"
    )


def test_fallback_ok_bypasses():
    """FALLBACK_OK=1 set edilmişse abort etmez (uyarır)."""
    code = (
        "import os; os.environ['JAX_PLATFORMS'] = 'cpu'; "
        "os.environ['FALLBACK_OK'] = '1'; "
        "from src.utils.gpu_guard import enforce_gpu_or_abort; "
        "enforce_gpu_or_abort(); print('continued')"
    )
    env = os.environ.copy()
    env["FALLBACK_OK"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, cwd=str(Path(__file__).resolve().parents[1]), env=env,
    )
    # FALLBACK_OK ile süreç abort etmez
    assert "continued" in result.stdout or result.returncode == 0, (
        f"FALLBACK_OK should bypass abort, got rc={result.returncode}, "
        f"stdout={result.stdout}, stderr={result.stderr}"
    )


def test_assert_array_on_gpu_passes():
    """JAX GPU array assert geçer."""
    code = (
        "from src.utils.gpu_guard import enforce_gpu_or_abort, assert_array_on_gpu; "
        "enforce_gpu_or_abort(); "
        "import jax.numpy as jnp; "
        "x = jnp.zeros((4, 4)); "
        "assert_array_on_gpu(x, 'x'); print('ok')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, cwd=str(Path(__file__).resolve().parents[1]),
    )
    assert result.returncode == 0 and "ok" in result.stdout, (
        f"failed: rc={result.returncode}, stderr={result.stderr}"
    )
