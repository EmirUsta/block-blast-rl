"""v9_capacity param count sanity testi.

v6b ↔ v9 trainable parametre oranını ölçer. Beklenen aralık 1.4-2.2:
features_dim 256→384 head'i +%89, net_arch [64,64]→[128,128] policy/value
mlp'yi ~4× genişletir. Toplam policy ~+%50-100 olmalı.
"""

from __future__ import annotations

import pytest
import torch as th
from sb3_contrib import MaskablePPO

from src.ai.policy import BlockBlastFeatureExtractor
from src.env.env import BlockBlastEnv


def _count_params(model: MaskablePPO) -> int:
    return sum(p.numel() for p in model.policy.parameters() if p.requires_grad)


def _build_model(
    features_dim: int,
    net_arch: dict | None,
    seed: int = 42,
) -> MaskablePPO:
    env = BlockBlastEnv(config_path="configs/env.yaml", seed=seed)
    pkw: dict = dict(
        features_extractor_class=BlockBlastFeatureExtractor,
        features_extractor_kwargs=dict(
            features_dim=features_dim,
            cnn_channels=(32, 64),
            history_embed_dim=16,
        ),
    )
    if net_arch is not None:
        pkw["net_arch"] = net_arch
    return MaskablePPO(
        "MultiInputPolicy",
        env,
        policy_kwargs=pkw,
        learning_rate=3e-4,
        n_steps=8,
        batch_size=8,
        verbose=0,
        seed=seed,
        device="cpu",
    )


@pytest.fixture(scope="module")
def v6b_params() -> int:
    model = _build_model(features_dim=256, net_arch=None)
    return _count_params(model)


@pytest.fixture(scope="module")
def v9_params() -> int:
    model = _build_model(features_dim=384, net_arch=dict(pi=[128, 128], vf=[128, 128]))
    return _count_params(model)


def test_v6b_param_count_baseline(v6b_params: int):
    # Sanity: v6b model en az 200K param içermeli (CNN + tray + head)
    assert v6b_params > 200_000, f"v6b too small: {v6b_params}"
    assert v6b_params < 1_000_000, f"v6b suspiciously large: {v6b_params}"
    print(f"v6b param count: {v6b_params:,}")


def test_v9_param_count_in_target_range(v6b_params: int, v9_params: int):
    ratio = v9_params / v6b_params
    print(f"v6b: {v6b_params:,} | v9: {v9_params:,} | ratio: {ratio:.2f}×")
    assert 1.4 <= ratio <= 2.2, (
        f"v9/v6b param ratio {ratio:.2f} outside [1.4, 2.2]; "
        f"v6b={v6b_params:,} v9={v9_params:,}"
    )


def test_v9_strictly_larger(v6b_params: int, v9_params: int):
    assert v9_params > v6b_params, "v9 must have more params than v6b"
