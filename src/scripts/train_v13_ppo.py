"""v13 Phase 3: BCAnchoredMaskablePPO finetune from BC ckpt.

3 fix mekanizması:
  1. value head co-trained BC ckpt (yani PPO başlangıçta value bootstrap'lı)
  2. ultra-conservative schedule (lr 5e-5→1.5e-4, target_kl=0.005, n_epochs=5)
  3. KL penalty BC reference (λ schedule 0.1 → 0 over 5M)

Kullanım:
    python -m src.scripts.train_v13_ppo \
        --bc-ckpt models/bc/v13_bc.zip \
        --total-timesteps 10000000 \
        --run-name v13_bc_value_ppo
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from src.ai.bc_anchored_ppo import BCAnchoredMaskablePPO
from src.ai.callbacks import RewardComponentLogger
from src.ai.policy import BlockBlastFeatureExtractor
from src.env.env import BlockBlastEnv


def _make_eval_env(config_path: str, seed: int):
    def _init() -> BlockBlastEnv:
        return BlockBlastEnv(config_path=config_path, seed=seed)
    return _init


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/ppo_v13_bc_ppo.yaml")
    parser.add_argument("--bc-ckpt", required=True)
    parser.add_argument("--run-name", default="v13_bc_value_ppo")
    parser.add_argument("--total-timesteps", type=int, default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.total_timesteps is not None:
        cfg["total_timesteps"] = int(args.total_timesteps)

    seed = int(cfg.get("seed", 42))
    n_envs = int(cfg["n_envs"])
    env_config = cfg["env_config"]

    # JAX vec env (training)
    from src.env.jax_vec_wrapper import JaxBlockBlastVecEnv
    train_env = JaxBlockBlastVecEnv(num_envs=n_envs, config_path=env_config, seed=seed)
    eval_env = DummyVecEnv([_make_eval_env(env_config, seed + 1000 + i) for i in range(2)])

    # Schedules — config-driven
    schedules = cfg.get("schedules", {}) or {}
    total_ts = int(cfg["total_timesteps"])

    def lr_schedule(progress_remaining: float) -> float:
        # progress_remaining: 1.0 (start) → 0.0 (end)
        elapsed_ts = (1.0 - progress_remaining) * total_ts
        ramp_end = float(schedules.get("lr_ramp_end_steps", 5_000_000))
        lr_start = float(schedules.get("lr_start", 5e-5))
        lr_end = float(schedules.get("lr_end", 1.5e-4))
        if elapsed_ts >= ramp_end:
            return lr_end
        f = elapsed_ts / max(1.0, ramp_end)
        return lr_start + f * (lr_end - lr_start)

    def kl_lambda_schedule(progress_remaining: float) -> float:
        elapsed_ts = (1.0 - progress_remaining) * total_ts
        ramp_end = float(schedules.get("kl_ramp_end_steps", 5_000_000))
        l_start = float(schedules.get("kl_lambda_start", 0.1))
        if elapsed_ts >= ramp_end:
            return 0.0
        f = elapsed_ts / max(1.0, ramp_end)
        return l_start * (1.0 - f)

    pkw = cfg.get("policy_kwargs", {})
    policy_kwargs = dict(
        features_extractor_class=BlockBlastFeatureExtractor,
        features_extractor_kwargs=dict(
            features_dim=int(pkw.get("features_dim", 256)),
            cnn_channels=tuple(pkw.get("cnn_channels", [32, 64])),
            history_embed_dim=int(pkw.get("history_embed_dim", 16)),
            fuse_clear_pressure=bool(pkw.get("fuse_clear_pressure", False)),
        ),
    )

    tb_log = cfg.get("tensorboard_log", "logs/tensorboard")
    Path(tb_log).mkdir(parents=True, exist_ok=True)

    print(f"Loading BC ckpt: {args.bc_ckpt}")
    bc_model = BCAnchoredMaskablePPO.load(
        args.bc_ckpt,
        env=train_env,
        tensorboard_log=tb_log,
        device=cfg.get("device", "auto"),
        custom_objects={"learning_rate": 5e-5, "target_kl": 0.005},
    )

    # Frozen BC policy: copy of current policy (deep copy so future updates
    # don't mutate it).
    bc_policy_frozen = copy.deepcopy(bc_model.policy)
    for p in bc_policy_frozen.parameters():
        p.requires_grad_(False)

    # Now construct the live model (also from BC ckpt).
    model = BCAnchoredMaskablePPO.load(
        args.bc_ckpt,
        env=train_env,
        tensorboard_log=tb_log,
        device=cfg.get("device", "auto"),
        custom_objects={
            "learning_rate": lr_schedule,
            "lr_schedule": lr_schedule,
            "target_kl": float(cfg["target_kl"]),
        },
    )
    model.bc_policy = bc_policy_frozen
    model.kl_lambda_schedule = kl_lambda_schedule

    # Hyperparam override (load sonrası — train.py'daki pattern)
    model.target_kl = float(cfg["target_kl"])
    model.ent_coef = float(cfg["ent_coef"])
    model.vf_coef = float(cfg["vf_coef"])
    model.gamma = float(cfg["gamma"])
    model.gae_lambda = float(cfg["gae_lambda"])
    model.n_epochs = int(cfg["n_epochs"])
    model.clip_range = lambda _: float(cfg["clip_range"])
    model.lr_schedule = lr_schedule
    if hasattr(model, "rollout_buffer") and model.rollout_buffer is not None:
        model.rollout_buffer.gamma = float(cfg["gamma"])
        model.rollout_buffer.gae_lambda = float(cfg["gae_lambda"])
    print(f"Override: lr_schedule (5e-5→1.5e-4 over 5M), target_kl={model.target_kl}, "
          f"n_epochs={model.n_epochs}, kl_lambda 0.1→0 over 5M")

    ckpt_dir = Path(f"models/checkpoints/{args.run_name}")
    best_dir = Path(f"models/best/{args.run_name}")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_dir.mkdir(parents=True, exist_ok=True)

    callbacks = [
        CheckpointCallback(
            save_freq=max(1, int(cfg.get("checkpoint_freq", 100_000)) // n_envs),
            save_path=str(ckpt_dir),
            name_prefix="ppo",
            save_replay_buffer=False,
        ),
        MaskableEvalCallback(
            eval_env,
            best_model_save_path=str(best_dir),
            log_path=str(best_dir),
            eval_freq=max(1, int(cfg.get("eval_freq", 25_000)) // n_envs),
            n_eval_episodes=int(cfg.get("n_eval_episodes", 20)),
            deterministic=True,
            render=False,
        ),
        RewardComponentLogger(),
    ]

    print(f"Run: {args.run_name}")
    print(f"Total timesteps: {int(cfg['total_timesteps']):,}")
    model.learn(
        total_timesteps=int(cfg["total_timesteps"]),
        callback=callbacks,
        tb_log_name=args.run_name,
        progress_bar=True,
    )

    final_path = ckpt_dir / "final.zip"
    model.save(str(final_path))
    print(f"Final model: {final_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
