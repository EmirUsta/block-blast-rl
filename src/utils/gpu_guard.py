"""GPU sıfır tolerans guard.

Script başında `enforce_gpu_or_abort()` çağır. GPU yoksa veya CPU device
kullanılıyorsa abort. Silent CPU fallback yasak.

Manual override: `FALLBACK_OK=1` env var setlenmişse uyarı verip devam eder
(kullanıcı bilinçli karar).
"""

from __future__ import annotations

import os
import sys


def enforce_gpu_or_abort():
    """Script başında çağır. GPU yoksa abort.

    Returns: default jax device (cuda).
    Raises: SystemExit(1) if GPU not available and FALLBACK_OK not set.
    """
    fallback_ok = os.environ.get("FALLBACK_OK", "").strip() in ("1", "true", "True", "yes")

    # cuda backend'i hard-set; 'gpu' rocm aramaya yol açıyor
    if not fallback_ok:
        os.environ["JAX_PLATFORMS"] = "cuda"

    try:
        import jax
    except Exception as e:
        sys.stderr.write(f"FATAL: JAX import failed: {e}\n")
        if not fallback_ok:
            sys.exit(1)
        return None

    try:
        gpus = jax.devices("gpu")
    except RuntimeError:
        gpus = []
    except Exception:
        gpus = []

    if not gpus:
        msg = (
            "FATAL: GPU JAX device not found.\n"
            f"  jax.devices() = {jax.devices()}\n"
            "  Set FALLBACK_OK=1 to bypass (CPU work allowed).\n"
        )
        sys.stderr.write(msg)
        if not fallback_ok:
            sys.exit(1)
        return None

    default_device = jax.devices()[0]
    is_gpu = "cuda" in str(default_device).lower() or "gpu" in str(default_device).lower()
    if not is_gpu:
        sys.stderr.write(
            f"FATAL: Default jax device is not GPU: {default_device}\n"
            "  Set FALLBACK_OK=1 to bypass.\n"
        )
        if not fallback_ok:
            sys.exit(1)

    print(f"[gpu_guard] OK: default device = {default_device}", flush=True)
    return default_device


def assert_array_on_gpu(arr, name: str = "array"):
    """JAX array'in GPU'da olduğunu doğrula. CPU'daysa abort."""
    fallback_ok = os.environ.get("FALLBACK_OK", "").strip() in ("1", "true", "True", "yes")
    devices = arr.devices() if hasattr(arr, "devices") else {arr.device()}
    is_gpu = any(
        "cuda" in str(d).lower() or "gpu" in str(d).lower() for d in devices
    )
    if not is_gpu:
        sys.stderr.write(f"FATAL: {name} on CPU device(s): {devices}\n")
        if not fallback_ok:
            sys.exit(1)
