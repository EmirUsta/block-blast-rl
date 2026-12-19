"""BCAnchoredMaskablePPO — MaskablePPO + KL penalty to a frozen BC policy.

v12'nin tanısı (BC+PPO collapse): erken PPO update'leri BC policy'sini
bozdu. v13 fix: PPO loss'a `λ * KL(π_current || π_bc)` ekle. λ schedule
ile başlangıçta yüksek (BC'ye sıkı bağ), zamanla 0 (saf PPO).

Yalnızca train() metodu override edilir. SB3 versiyonu: 2.3.x test edildi.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch as th
import torch.nn.functional as F
from gymnasium import spaces
from sb3_contrib import MaskablePPO
from stable_baselines3.common.utils import explained_variance


class BCAnchoredMaskablePPO(MaskablePPO):
    """MaskablePPO + frozen BC reference policy KL penalty.

    Args:
        bc_policy: Frozen reference policy (MaskableActorCriticPolicy). Ağırlıkları
            requires_grad=False olmalı; init'te biz halledersek de bypass'lı tutarız.
        kl_lambda_schedule: callable(progress_remaining: float) -> float.
            progress_remaining = 1.0 başlangıç, 0.0 son. Linear decay için
            örn. `lambda p: 0.1 * p`.
    """

    def __init__(self, *args, bc_policy=None, kl_lambda_schedule=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.bc_policy = bc_policy
        if self.bc_policy is not None:
            for p in self.bc_policy.parameters():
                p.requires_grad_(False)
            self.bc_policy.eval()
            self.bc_policy.to(self.device)
        self.kl_lambda_schedule = kl_lambda_schedule

    def _current_kl_lambda(self) -> float:
        if self.kl_lambda_schedule is None or self.bc_policy is None:
            return 0.0
        return float(self.kl_lambda_schedule(self._current_progress_remaining))

    @staticmethod
    def _categorical_kl(logits_p: th.Tensor, logits_q: th.Tensor,
                       mask: th.Tensor) -> th.Tensor:
        """KL(P || Q) where P, Q masked categorical distributions.

        logits_*: (B, A) raw logits BEFORE masking.
        mask: (B, A) bool.

        Mask uygulamış softmax: invalid action'lara -inf logit.
        """
        neg_inf = th.finfo(logits_p.dtype).min
        mask_b = mask.bool() if mask.dtype != th.bool else mask
        masked_p = th.where(mask_b, logits_p, th.full_like(logits_p, neg_inf))
        masked_q = th.where(mask_b, logits_q, th.full_like(logits_q, neg_inf))
        log_p = F.log_softmax(masked_p, dim=-1)
        log_q = F.log_softmax(masked_q, dim=-1)
        p = log_p.exp()
        # KL(P||Q) = Σ p * (log p - log q); invalid action'larda p=0 → 0 katkı
        kl = (p * (log_p - log_q)).sum(dim=-1)
        return kl

    def _bc_logits(self, obs, masks):
        """BC policy raw logits (mask uygulanmadan)."""
        with th.no_grad():
            features = self.bc_policy.extract_features(obs)
            if self.bc_policy.share_features_extractor:
                latent_pi, _ = self.bc_policy.mlp_extractor(features)
            else:
                pi_features, _ = features
                latent_pi = self.bc_policy.mlp_extractor.forward_actor(pi_features)
            dist = self.bc_policy._get_action_dist_from_latent(latent_pi)
            # MaskableCategoricalDistribution.distribution.logits raw logits (mask UYGULANMAMIŞ)
            return dist.distribution.logits

    def _current_logits(self, obs):
        features = self.policy.extract_features(obs)
        if self.policy.share_features_extractor:
            latent_pi, _ = self.policy.mlp_extractor(features)
        else:
            pi_features, _ = features
            latent_pi = self.policy.mlp_extractor.forward_actor(pi_features)
        dist = self.policy._get_action_dist_from_latent(latent_pi)
        return dist.distribution.logits

    def train(self) -> None:  # noqa: C901 — SB3 metoduna birebir paralel
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)

        cur_lambda = self._current_kl_lambda()

        entropy_losses = []
        pg_losses, value_losses = [], []
        clip_fractions = []
        kl_to_bc_values = []
        continue_training = True

        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = rollout_data.actions.long().flatten()

                values, log_prob, entropy = self.policy.evaluate_actions(
                    rollout_data.observations,
                    actions,
                    action_masks=rollout_data.action_masks,
                )
                values = values.flatten()

                advantages = rollout_data.advantages
                if self.normalize_advantage:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                ratio = th.exp(log_prob - rollout_data.old_log_prob)
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()
                pg_losses.append(policy_loss.item())
                clip_fraction = th.mean((th.abs(ratio - 1) > clip_range).float()).item()
                clip_fractions.append(clip_fraction)

                if self.clip_range_vf is None:
                    values_pred = values
                else:
                    values_pred = rollout_data.old_values + th.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                    )
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())

                if entropy is None:
                    entropy_loss = -th.mean(-log_prob)
                else:
                    entropy_loss = -th.mean(entropy)
                entropy_losses.append(entropy_loss.item())

                # Standard PPO loss
                loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss

                # === KL anchor BC reference policy ===
                if self.bc_policy is not None and cur_lambda > 0.0:
                    cur_logits = self._current_logits(rollout_data.observations)
                    bc_logits = self._bc_logits(rollout_data.observations,
                                                rollout_data.action_masks)
                    kl_to_bc = self._categorical_kl(
                        cur_logits, bc_logits, rollout_data.action_masks
                    ).mean()
                    kl_to_bc_values.append(kl_to_bc.item())
                    loss = loss + cur_lambda * kl_to_bc
                # ===========================

                with th.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = th.mean((th.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)

                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(f"Early stopping at step {epoch} due to reaching max kl: "
                              f"{approx_kl_div:.4f}")
                    break

                self.policy.optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(
            self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten()
        )

        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)
        # KL anchor logs
        self.logger.record("bc_ppo/lambda_current", cur_lambda)
        if kl_to_bc_values:
            self.logger.record("bc_ppo/kl_to_bc_policy", float(np.mean(kl_to_bc_values)))
        else:
            self.logger.record("bc_ppo/kl_to_bc_policy", 0.0)
