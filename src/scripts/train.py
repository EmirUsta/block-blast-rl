"""MaskablePPO eğitim scripti — sade.

Kullanım:
    python -m src.scripts.train --config configs/ppo.yaml
    python -m src.scripts.train --config configs/ppo.yaml --total-timesteps 500000 --run-name run1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from src.ai.callbacks import GammaAnnealCallback, RewardComponentLogger
from src.ai.policy import BlockBlastFeatureExtractor
from src.env.batch_env import BlockBlastBatchEnv
from src.env.env import BlockBlastEnv
# JAX env import lazy yapılır (use_jax=True olunca) — JAX kurulu değilse
# baseline numpy/subproc kullanıcılarını import error ile kırmasın.


def _make_env(config_path: str, seed: int):
    def _init() -> BlockBlastEnv:
        return BlockBlastEnv(config_path=config_path, seed=seed)
    return _init


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/ppo.yaml")
    parser.add_argument("--total-timesteps", type=int, default=None,
                        help="config'i override eder")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--continue-from", default=None,
                        help="Önceden kaydedilmiş .zip checkpoint")
    parser.add_argument("--use-subproc", action="store_true",
                        help="SubprocVecEnv kullan (default: DummyVecEnv)")
    parser.add_argument("--use-batch", action="store_true",
                        help="BlockBlastBatchEnv (tek-process vectorized) kullan; --use-subproc'i ezer")
    parser.add_argument("--use-jax", action="store_true",
                        help="JaxBlockBlastVecEnv (GPU-resident) kullan; --use-batch ve --use-subproc'i ezer")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.total_timesteps is not None:
        cfg["total_timesteps"] = int(args.total_timesteps)

    run_name = args.run_name or Path(args.config).stem
    n_envs = int(cfg["n_envs"])
    seed = int(cfg.get("seed", 42))

    eval_fns = [_make_env(cfg["env_config"], seed + 1000 + i) for i in range(2)]

    if args.use_jax:
        from src.env.jax_vec_wrapper import JaxBlockBlastVecEnv
        train_env = JaxBlockBlastVecEnv(num_envs=n_envs, config_path=cfg["env_config"], seed=seed)
        eval_env = DummyVecEnv(eval_fns)
    elif args.use_batch:
        train_env = BlockBlastBatchEnv(num_envs=n_envs, config_path=cfg["env_config"], seed=seed)
        eval_env = DummyVecEnv(eval_fns)
    elif args.use_subproc:
        env_fns = [_make_env(cfg["env_config"], seed + i) for i in range(n_envs)]
        train_env = SubprocVecEnv(env_fns)
        eval_env = SubprocVecEnv(eval_fns)
    else:
        env_fns = [_make_env(cfg["env_config"], seed + i) for i in range(n_envs)]
        train_env = DummyVecEnv(env_fns)
        eval_env = DummyVecEnv(eval_fns)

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
    # net_arch: opt-in. Yoksa SB3 default (pi=[64,64], vf=[64,64]) kalır
    # → v6b/eski runlar etkilenmez. Config'te {pi: [...], vf: [...]} dict'i.
    if "net_arch" in pkw:
        na = pkw["net_arch"]
        policy_kwargs["net_arch"] = dict(
            pi=list(na["pi"]),
            vf=list(na["vf"]),
        )

    tb_log = cfg.get("tensorboard_log", "logs/tensorboard")
    Path(tb_log).mkdir(parents=True, exist_ok=True)

    if args.continue_from and Path(args.continue_from).exists():
        print(f"Continuing from: {args.continue_from}")
        model = MaskablePPO.load(
            args.continue_from,
            env=train_env,
            tensorboard_log=tb_log,
            device=cfg.get("device", "auto"),
        )
        # Fine-tune hyperparam override (BC → PPO için kritik):
        # cfg'teki lr / target_kl / clip_range / ent_coef değerleri zip'teki
        # default'ları geçersiz kılar. v12 BC fine-tune burada lr ve target_kl'yi
        # düşük ayarlar — BC weights'ten uzaklaşmayı yavaşlatır.
        model.learning_rate = float(cfg["learning_rate"])
        model.target_kl = float(cfg["target_kl"])
        model.clip_range = lambda _: float(cfg["clip_range"])
        model.ent_coef = float(cfg["ent_coef"])
        model.vf_coef = float(cfg["vf_coef"])
        model.gamma = float(cfg["gamma"])
        model.gae_lambda = float(cfg["gae_lambda"])
        model.n_epochs = int(cfg["n_epochs"])
        # SB3 lr schedule: predictable callable
        model.lr_schedule = lambda _: float(cfg["learning_rate"])
        # Buffer gamma sync (v8 dersi)
        if hasattr(model, "rollout_buffer") and model.rollout_buffer is not None:
            model.rollout_buffer.gamma = float(cfg["gamma"])
            model.rollout_buffer.gae_lambda = float(cfg["gae_lambda"])
        print(f"  Override: lr={cfg['learning_rate']} target_kl={cfg['target_kl']} "
              f"clip={cfg['clip_range']} ent={cfg['ent_coef']}")
    else:
        model = MaskablePPO(
            cfg["policy"],
            train_env,
            learning_rate=float(cfg["learning_rate"]),
            n_steps=int(cfg["n_steps"]),
            batch_size=int(cfg["batch_size"]),
            n_epochs=int(cfg["n_epochs"]),
            gamma=float(cfg["gamma"]),
            gae_lambda=float(cfg["gae_lambda"]),
            clip_range=float(cfg["clip_range"]),
            ent_coef=float(cfg["ent_coef"]),
            vf_coef=float(cfg["vf_coef"]),
            max_grad_norm=float(cfg["max_grad_norm"]),
            target_kl=float(cfg["target_kl"]),
            policy_kwargs=policy_kwargs,
            tensorboard_log=tb_log,
            verbose=int(cfg.get("verbose", 1)),
            seed=seed,
            device=cfg.get("device", "auto"),
        )

    ckpt_dir = Path(f"models/checkpoints/{run_name}")
    best_dir = Path(f"models/best/{run_name}")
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
        # JAX VecEnv reward decomposition logging (rew/step_bonus,
        # rew/line_clear, rew/terminal). info[0]["rew_components"]'i okur.
        # Numpy backend kullanıldığında info[0]'da bu alan olmaz → no-op.
        RewardComponentLogger(),
    ]

    # Opt-in γ linear annealing (v8). Default: kapalı; sadece config'te
    # gamma_anneal.enabled=true ise aktif. v6b/v7 runları etkilenmez.
    ga = cfg.get("gamma_anneal") or {}
    if ga.get("enabled", False):
        callbacks.append(GammaAnnealCallback(
            gamma_start=float(ga["start"]),
            gamma_end=float(ga["end"]),
            anneal_steps=int(ga["steps"]),
        ))
        print(f"γ anneal: {ga['start']} → {ga['end']} over {int(ga['steps']):,} steps")

    print(f"Run: {run_name}")
    print(f"Total timesteps: {int(cfg['total_timesteps']):,}")
    print(f"n_envs: {n_envs} | n_steps: {cfg['n_steps']} | batch: {cfg['batch_size']}")
    print(f"gamma={cfg['gamma']} | ent={cfg['ent_coef']} | vf={cfg['vf_coef']}")

    model.learn(
        total_timesteps=int(cfg["total_timesteps"]),
        callback=callbacks,
        tb_log_name=run_name,
        progress_bar=True,
    )

    final_path = ckpt_dir / "final.zip"
    model.save(str(final_path))
    print(f"Final model: {final_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
