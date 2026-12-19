"""v13 Phase 2: dual-loss BC. Policy CE + Value MSE (Monte Carlo returns).

v12'nin "PPO BC'yi bozdu" tanısı: BC sadece policy log_prob loss kullandı,
value head sıfırdan kaldı → PPO erken fazda value-bozuk gradient'lerle
policy'i bozdu.

v13 fix: value head'i de BC sırasında train et. V(s) ≈ G_t(s); böylece
PPO başlarken advantage hesabı doğru, KL drift yavaşlar.

Loss = α · CE(policy, action; mask) + β · MSE(V(s), G_t)
α=1.0, β=0.5 (Adam'da gradient norm dengesi sayesinde implicit auto-balance;
empirik gözlem: G_t scale ~10-25, CE scale ~1-2 → β ile düzelt).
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
    n_eps = int(episode_id.max()) + 1
    perm = rng.permutation(n_eps)
    val_eps = set(perm[:val_episodes].tolist())
    is_val = np.array([eid in val_eps for eid in episode_id])
    return ~is_val, is_val


def _batched_iter(idx, batch_size, rng, shuffle):
    if shuffle:
        idx = rng.permutation(idx)
    for i in range(0, len(idx), batch_size):
        yield idx[i : i + batch_size]


def _move_obs(data, batch_idx, device):
    return {k: th.from_numpy(data[k][batch_idx]).to(device) for k in OBS_KEYS}


def _compute_loss(policy, obs, actions, masks, returns, alpha, beta):
    values, log_prob, _ = policy.evaluate_actions(obs, actions, action_masks=masks)
    policy_loss = -log_prob.mean()
    value_loss = th.nn.functional.mse_loss(values.flatten(), returns)
    return policy_loss * alpha + value_loss * beta, policy_loss, value_loss


def _validation(policy, data, val_idx, batch_size, device, alpha, beta):
    policy.eval()
    losses_p, losses_v, ev_total = [], [], []
    correct = 0
    total = 0
    with th.no_grad():
        for batch in _batched_iter(val_idx, batch_size, np.random.default_rng(0), shuffle=False):
            obs = _move_obs(data, batch, device)
            actions = th.from_numpy(data["action"][batch]).to(device)
            masks = th.from_numpy(data["action_mask"][batch]).to(device)
            returns = th.from_numpy(data["mc_return"][batch]).to(device)
            _, lp, lv = _compute_loss(policy, obs, actions, masks, returns, alpha, beta)
            losses_p.append(lp.item() * len(batch))
            losses_v.append(lv.item() * len(batch))

            # Top-1 acc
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

            # Value EV: 1 - var(y - V) / var(y)
            values, _, _ = policy.evaluate_actions(obs, actions, action_masks=masks)
            ev_total.append((returns.cpu().numpy(), values.flatten().cpu().numpy()))
    policy.train()
    pl = sum(losses_p) / max(1, total)
    vl = sum(losses_v) / max(1, total)
    acc = correct / max(1, total)
    # Stitched EV
    y = np.concatenate([t[0] for t in ev_total])
    yhat = np.concatenate([t[1] for t in ev_total])
    var_y = float(np.var(y))
    ev = float(1.0 - np.var(y - yhat) / max(1e-8, var_y))
    return pl, vl, acc, ev


def _env_eval(model, config, episodes, seed):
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
    return {"ep_len_mean": float(L.mean()), "score_mean": float(S.mean()),
            "clears_mean": float(C.mean())}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config", default="configs/env_v11.yaml")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--val-episodes", type=int, default=1500)
    parser.add_argument("--env-eval-episodes", type=int, default=200)
    parser.add_argument("--env-eval-every", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="models/bc/v13_bc.zip")
    parser.add_argument("--target-acc", type=float, default=0.85)
    parser.add_argument("--target-env-eplen", type=float, default=35.0)
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.dataset}...")
    data = dict(np.load(args.dataset))
    if "mc_return" not in data:
        raise SystemExit("Dataset must contain mc_return key (run gen_bc_dataset_v13.py)")
    print(f"States: {len(data['action']):,}")
    print(f"  G_t mean={data['mc_return'].mean():.2f} std={data['mc_return'].std():.2f}")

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
        n_steps=8, batch_size=8, n_epochs=1,
        verbose=0,
        policy_kwargs=policy_kwargs,
        seed=args.seed,
        device="auto",
    )
    device = model.device
    policy = model.policy
    optimizer = th.optim.Adam(policy.parameters(), lr=args.lr)
    n_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"Policy params: {n_params:,}")

    rng = np.random.default_rng(args.seed)
    train_mask, val_mask = _split_indices(data["episode_id"], args.val_episodes, rng)
    train_idx = np.flatnonzero(train_mask)
    val_idx = np.flatnonzero(val_mask)
    print(f"Train: {len(train_idx):,} | Val: {len(val_idx):,}")

    best_eval_eplen = 0.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        policy.train()
        train_pl, train_vl = [], []
        for batch in _batched_iter(train_idx, args.batch_size, rng, shuffle=True):
            obs = _move_obs(data, batch, device)
            actions = th.from_numpy(data["action"][batch]).to(device)
            masks = th.from_numpy(data["action_mask"][batch]).to(device)
            returns = th.from_numpy(data["mc_return"][batch]).to(device)
            loss, lp, lv = _compute_loss(policy, obs, actions, masks, returns,
                                         args.alpha, args.beta)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_pl.append(lp.item())
            train_vl.append(lv.item())
        tp = float(np.mean(train_pl))
        tv = float(np.mean(train_vl))
        vp, vv, vacc, vev = _validation(policy, data, val_idx, args.batch_size, device,
                                         args.alpha, args.beta)
        ep_time = time.time() - t0
        msg = (f"Epoch {epoch:>2} | train pl={tp:.4f} vl={tv:.2f} | "
               f"val pl={vp:.4f} vl={vv:.2f} acc={vacc:.4f} EV={vev:.4f} "
               f"({ep_time:.1f}s)")

        env_eval = None
        if epoch % args.env_eval_every == 0 or epoch == args.epochs:
            env_eval = _env_eval(model, args.config, args.env_eval_episodes, seed=12345)
            msg += f" | env ep_len={env_eval['ep_len_mean']:.1f}"
            if env_eval["ep_len_mean"] > best_eval_eplen:
                best_eval_eplen = env_eval["ep_len_mean"]
                model.save(str(out_path))

        print(msg, flush=True)

        if vacc >= args.target_acc:
            print(f"Hit val_acc target {args.target_acc}; early stop.")
            break
        if env_eval is not None and env_eval["ep_len_mean"] >= args.target_env_eplen:
            print(f"Hit env eval target {args.target_env_eplen}; early stop.")
            break

    if not out_path.exists():
        model.save(str(out_path))
    print(f"\nBest env eval ep_len: {best_eval_eplen:.1f}")
    print(f"Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
