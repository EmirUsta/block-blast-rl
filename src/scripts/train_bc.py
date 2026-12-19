"""Phase 2: Behavioral Cloning over Greedy B trajectories.

SB3 MaskablePPO modelini supervised cross-entropy ile train eder. Action
mask uygulanmış distribution üzerinde -log_prob(greedy_action) loss.

Çıktı: SB3 zip (PPO finetune `MaskablePPO.load` ile yükleyebilsin).

Kullanım:
    python -m src.scripts.train_bc --dataset data/bc_greedy_b_30000.npz \
        --epochs 20 --batch-size 4096 --val-episodes 1500 \
        --env-eval-episodes 200 --env-eval-every 5
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch as th
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv

from src.ai.policy import BlockBlastFeatureExtractor
from src.env.env import BlockBlastEnv


OBS_KEYS = ("grid", "placements", "tray", "tray_shapes", "history", "meta", "clear_pressure")


def _make_env(config_path: str, seed: int):
    def _init() -> BlockBlastEnv:
        return BlockBlastEnv(config_path=config_path, seed=seed)
    return _init


def _split_indices(episode_id: np.ndarray, val_episodes: int, rng: np.random.Generator):
    """Episode-bazlı train/val split (state-bazlı değil — sızıntı önlenir)."""
    n_eps = int(episode_id.max()) + 1
    if val_episodes >= n_eps:
        raise ValueError(f"val_episodes {val_episodes} >= total episodes {n_eps}")
    perm = rng.permutation(n_eps)
    val_eps = set(perm[:val_episodes].tolist())
    is_val = np.array([eid in val_eps for eid in episode_id])
    return ~is_val, is_val


def _batched_iter(idx: np.ndarray, batch_size: int, rng: np.random.Generator, shuffle: bool):
    if shuffle:
        idx = rng.permutation(idx)
    for i in range(0, len(idx), batch_size):
        yield idx[i : i + batch_size]


def _move_obs(data: dict, batch_idx: np.ndarray, device: th.device) -> dict:
    out = {}
    for k in OBS_KEYS:
        arr = data[k][batch_idx]
        out[k] = th.from_numpy(arr).to(device)
    return out


def _validation_accuracy(
    model: MaskablePPO,
    data: dict,
    val_idx: np.ndarray,
    batch_size: int,
    device: th.device,
) -> tuple[float, float]:
    """Returns (loss_mean, top1_accuracy)."""
    policy = model.policy
    policy.eval()
    losses = []
    correct = 0
    total = 0
    with th.no_grad():
        for batch in _batched_iter(val_idx, batch_size, np.random.default_rng(0), shuffle=False):
            obs = _move_obs(data, batch, device)
            actions = th.from_numpy(data["action"][batch]).to(device)
            masks = th.from_numpy(data["action_mask"][batch]).to(device)
            _, log_prob, _ = policy.evaluate_actions(obs, actions, action_masks=masks)
            loss = -log_prob.mean()
            losses.append(loss.item() * len(batch))

            # Top-1 accuracy
            features = policy.extract_features(obs)
            if policy.share_features_extractor:
                latent_pi, _ = policy.mlp_extractor(features)
            else:
                pi_features, _ = features
                latent_pi = policy.mlp_extractor.forward_actor(pi_features)
            dist = policy._get_action_dist_from_latent(latent_pi)
            dist.apply_masking(masks)
            preds = dist.distribution.probs.argmax(dim=-1)
            correct += (preds == actions).sum().item()
            total += len(batch)
    policy.train()
    return float(sum(losses) / max(1, total)), float(correct / max(1, total))


def _env_eval(model: MaskablePPO, config: str, episodes: int, seed: int) -> dict:
    env = BlockBlastEnv(config_path=config, seed=seed)
    lengths, scores, clears = [], [], []
    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        done = False
        ep_len = 0
        ep_lines = 0
        while not done:
            mask = info["action_mask"]
            action, _ = model.predict(obs, action_masks=mask, deterministic=True)
            obs, _, term, trunc, info = env.step(int(action))
            ep_len += 1
            ep_lines += int(info.get("cleared_lines", 0))
            done = term or trunc
        lengths.append(ep_len)
        scores.append(int(info.get("score", 0)))
        clears.append(ep_lines)
    L = np.array(lengths); S = np.array(scores); C = np.array(clears)
    return {
        "ep_len_mean": float(L.mean()),
        "ep_len_median": float(np.median(L)),
        "ep_len_max": int(L.max()),
        "score_mean": float(S.mean()),
        "clears_mean": float(C.mean()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config", default="configs/env_v11.yaml")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val-episodes", type=int, default=1500)
    parser.add_argument("--env-eval-episodes", type=int, default=200)
    parser.add_argument("--env-eval-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="models/bc/v12_bc.zip")
    parser.add_argument("--target-acc", type=float, default=0.85)
    parser.add_argument("--target-env-eplen", type=float, default=38.0)
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.dataset}...")
    t0 = time.time()
    data = dict(np.load(args.dataset))
    print(f"Loaded {len(data['action']):,} states ({time.time()-t0:.1f}s)")
    print(f"  ep count: {int(data['episode_id'].max())+1}")
    print(f"  ep_len mean={data['episode_length'].mean():.1f} "
          f"median={np.median(data['episode_length']):.0f} max={data['episode_length'].max()}")

    # Build SB3 model with v11 policy kwargs
    train_env = DummyVecEnv([_make_env(args.config, args.seed)])
    policy_kwargs = dict(
        features_extractor_class=BlockBlastFeatureExtractor,
        features_extractor_kwargs=dict(
            features_dim=256,
            cnn_channels=(32, 64),
            history_embed_dim=16,
            fuse_clear_pressure=True,
        ),
    )
    model = MaskablePPO(
        "MultiInputPolicy",
        train_env,
        learning_rate=args.lr,
        n_steps=8,         # PPO için anlamsız; sadece model build için
        batch_size=8,
        n_epochs=1,
        verbose=0,
        policy_kwargs=policy_kwargs,
        seed=args.seed,
        device="auto",
    )
    device = model.device
    policy = model.policy
    n_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"Policy params: {n_params:,}")

    # Optimizer
    optimizer = th.optim.Adam(policy.parameters(), lr=args.lr)

    # Episode-bazlı split
    rng = np.random.default_rng(args.seed)
    train_mask, val_mask = _split_indices(data["episode_id"], args.val_episodes, rng)
    train_idx = np.flatnonzero(train_mask)
    val_idx = np.flatnonzero(val_mask)
    print(f"Train: {len(train_idx):,} states ({train_mask.sum()} masked) | "
          f"Val: {len(val_idx):,} states")

    best_eval_eplen = 0.0
    history = []
    for epoch in range(1, args.epochs + 1):
        t_epoch = time.time()
        policy.train()
        train_losses = []
        for batch in _batched_iter(train_idx, args.batch_size, rng, shuffle=True):
            obs = _move_obs(data, batch, device)
            actions = th.from_numpy(data["action"][batch]).to(device)
            masks = th.from_numpy(data["action_mask"][batch]).to(device)
            _, log_prob, _ = policy.evaluate_actions(obs, actions, action_masks=masks)
            loss = -log_prob.mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        train_loss = float(np.mean(train_losses))
        val_loss, val_acc = _validation_accuracy(model, data, val_idx, args.batch_size, device)
        epoch_time = time.time() - t_epoch
        msg = (f"Epoch {epoch:>2} | train_loss={train_loss:.4f} "
               f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
               f"({epoch_time:.1f}s)")

        env_eval = None
        if epoch % args.env_eval_every == 0 or epoch == args.epochs:
            env_eval = _env_eval(model, args.config, args.env_eval_episodes, seed=12345)
            msg += (f" | env_eval ep_len={env_eval['ep_len_mean']:.1f} "
                    f"score={env_eval['score_mean']:.1f}")
            if env_eval["ep_len_mean"] > best_eval_eplen:
                best_eval_eplen = env_eval["ep_len_mean"]
                model.save(str(out_path))

        print(msg, flush=True)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "val_acc": val_acc, "env_eval": env_eval})

        if val_acc >= args.target_acc:
            print(f"Hit val_acc target {args.target_acc}; stopping early.")
            break
        if env_eval is not None and env_eval["ep_len_mean"] >= args.target_env_eplen:
            print(f"Hit env eval target {args.target_env_eplen}; stopping early.")
            break

    if not out_path.exists():
        # Yine de kaydet (en azından final state)
        model.save(str(out_path))
    print(f"\nBest env eval ep_len: {best_eval_eplen:.1f}")
    print(f"Saved model to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
