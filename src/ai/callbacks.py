"""SB3 callback'leri.

`RewardComponentLogger`: JaxBlockBlastVecEnv (ya da uyumlu başka VecEnv)
infos[0]["rew_components"] alanından reward bileşenlerini okuyup
TensorBoard'a yazar. Her rollout sonu (n_steps × n_envs step) bir kez
ortalama yazar.

JaxBlockBlastVecEnv her step'te infos[0]["rew_components"] = {
    "step": float,           # batch ortalama r_step (game_over hariç)
    "line_clear": float,     # batch ortalama r_line_clear
    "terminal": float,       # batch ortalama r_terminal (sadece game_over'larda nonzero)
    "clears_step_mean": float,
    "clears_step_max": int,
} koyar; bu callback bu sözlüklerin running mean'ini tutar ve rollout
sonu TB'ye yazar.

`GammaAnnealCallback`: PPO discount factor γ'yi training boyunca linear
schedule ile günceller. SB3'te γ iki yerde tutulur:
  - model.gamma (algorithm-level)
  - model.rollout_buffer.gamma (RolloutBuffer.__init__'te kopyalanır,
    GAE return/advantage hesabı bunu kullanır — buffers.py L433-434)
Callback ikisini birden senkronize tutar. Update _on_rollout_start'ta
yapılır; rollout sırasında γ sabit kalır (GAE tek γ ile hesaplanır).
"""

from __future__ import annotations

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class RewardComponentLogger(BaseCallback):
    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose=verbose)
        self._reset_acc()

    def _reset_acc(self) -> None:
        self._sum_step = 0.0
        self._sum_lc = 0.0
        self._sum_term = 0.0
        self._sum_clears = 0.0
        self._max_clears = 0
        self._n_steps = 0

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        if not infos:
            return True
        comp = infos[0].get("rew_components")
        if comp is None:
            return True
        self._sum_step += float(comp["step"])
        self._sum_lc += float(comp["line_clear"])
        self._sum_term += float(comp["terminal"])
        self._sum_clears += float(comp["clears_step_mean"])
        cm = int(comp["clears_step_max"])
        if cm > self._max_clears:
            self._max_clears = cm
        self._n_steps += 1
        return True

    def _on_rollout_end(self) -> None:
        if self._n_steps == 0:
            return
        n = self._n_steps
        self.logger.record("rew/step_bonus", self._sum_step / n)
        self.logger.record("rew/line_clear", self._sum_lc / n)
        self.logger.record("rew/terminal", self._sum_term / n)
        self.logger.record("rew/clears_step_mean", self._sum_clears / n)
        self.logger.record("rew/clears_step_max", self._max_clears)
        self._reset_acc()


class GammaAnnealCallback(BaseCallback):
    """γ'yi linear schedule ile gamma_start → gamma_end'e anneal eder.

    progress = clip(num_timesteps / anneal_steps, 0, 1)
    γ(t) = gamma_start + (gamma_end - gamma_start) * progress

    `_on_rollout_start`'ta günceller — rollout sırasında γ değişmez (GAE
    return tek γ ile hesaplanır). Hem `model.gamma` hem
    `model.rollout_buffer.gamma` senkron tutulur (SB3 RolloutBuffer
    init'te kendi kopyasını saklar; GAE math o kopyayı okur).
    """

    def __init__(
        self,
        gamma_start: float,
        gamma_end: float,
        anneal_steps: int,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose=verbose)
        self.gamma_start = float(gamma_start)
        self.gamma_end = float(gamma_end)
        self.anneal_steps = int(anneal_steps)

    def schedule(self, t: int) -> float:
        """Saf schedule fonksiyonu — test edilebilirlik için."""
        if self.anneal_steps <= 0:
            return self.gamma_end
        progress = min(max(t / self.anneal_steps, 0.0), 1.0)
        return self.gamma_start + (self.gamma_end - self.gamma_start) * progress

    def _apply(self, new_gamma: float) -> None:
        self.model.gamma = new_gamma
        rb = getattr(self.model, "rollout_buffer", None)
        if rb is not None:
            rb.gamma = new_gamma

    def _on_training_start(self) -> None:
        # İlk rollout başlamadan model.gamma ve buffer.gamma'yı schedule'a
        # senkronla (config seed'i 0.99 olsa bile callback init/start'ta
        # değiştirebilir).
        self._apply(self.schedule(int(self.num_timesteps)))

    def _on_rollout_start(self) -> None:
        new_gamma = self.schedule(int(self.num_timesteps))
        self._apply(new_gamma)
        self.logger.record("rollout/gamma_current", new_gamma)

    def _on_step(self) -> bool:
        return True
