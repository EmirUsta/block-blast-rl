# v13_bc_value_then_ppo — value head co-trained BC + ultra-conservative PPO + KL anchor

## 1. v12 collapse diagnostic

v12 BC-only ep_len **27.0** → BC+PPO ep_len **22.0** (−%18.5, v6b plato).

İlk 1M PPO update'leri (TB):
- approx_kl 0.0059 (son 1M'in 2.3×)
- clip_fraction 0.0585 (son 1M'in 2.7×)
- rollout/ep_len 19.19 (BC start 27'den hızlı düşüş)

Final 1M:
- EV 0.74 (tarihte en yüksek), value_loss 9.96 (en düşük), KL 0.0026
- ep_len 21.65 ≈ v6b plato

**Tanı**: BC sadece policy log_prob loss'u kullandı; **value head sıfırdan
başladı**. PPO ilk rollout'ta value bootstrap'sız → advantage = G_t − 0 ≈
büyük gradient → policy update'leri BC weights'ini bozdu. Bir kez bozulunca
v6b basin'ine çekildi.

target_kl=0.015 (v12) bu ilk büyük adımı durdurmaya yetmedi: KL early-
stopping rollout-içinde, ama ilk **rollout ortalama** advantage zaten
büyük (value=0 başlangıç).

## 2. 3 fix mekanizması

### 2.1 Value head co-trained BC

Loss = α · CE(π, a) + β · MSE(V(s), G_t).
- G_t = MC return, γ=0.99, episode-internal geriye doğru hesap
- α=1.0 (policy odak)
- β=0.05 (auto-karar; brief 0.5 önerdi ama ilk denemede value loss
  policy gradient'i ezdi → val_acc 0.52, env 22.1; β=0.05 ile val_acc
  0.59, env 25.2)

V(s) ≈ G(s) ⇒ A_0 = G − V ≈ 0 ⇒ ilk PPO update küçük gradient ⇒ BC
weights'ten yumuşak ayrılma.

### 2.2 Ultra-conservative PPO schedule

| Param | v6b | v12 | **v13** |
|---|---|---|---|
| learning_rate | 3e-4 | 1.5e-4 | **5e-5 → 1.5e-4 (5M ramp)** |
| target_kl | 0.03 | 0.015 | **0.005** |
| n_epochs | 10 | 10 | **5** |
| total_timesteps | 10M | 10M | 10M |

3 ayrı eksen: per-update step size ↓ (lr), update sayısı ↓ (n_epochs),
update'in maksimum büyüklüğü ↓ (target_kl).

### 2.3 KL anchor BC reference policy

`BCAnchoredMaskablePPO` (`src/ai/bc_anchored_ppo.py`) — SB3
MaskablePPO subclass:
```
loss = L_ppo + λ * KL(π_current || π_bc)
```
- π_bc: deep-copied frozen BC policy (requires_grad=False)
- λ schedule: linear 0.1 → 0 over 5M, sonra 0 (saf PPO)
- KL: masked categorical KL — invalid action'lara 0 katkı
- `bc_ppo/kl_to_bc_policy` ve `bc_ppo/lambda_current` TB'ye log'lanır

target_kl PPO'nun standart fren'i (rollout-içi KL early-stopping); KL
anchor doğrudan **gradient seviyesinde** BC drift'i cezalandırır.

## 3. β = 0.5 → 0.05 ayarı

İlk denemede β=0.5: epoch 4 val_acc 0.50, env 22.4 (v12'nin 23.7'sinden
düşük). Value loss MSE scale ~309 başlangıç, β=0.5 → 154; policy CE ~2.5'in
60×'ı. Feature extractor paylaşımlı olduğu için value gradient feature'ları
G_t'ye optimize ediyor, policy quality düşüyor.

β=0.05: val_acc 0.59 (v12 0.69'un altında, %0 yerine küçük β'da kabul
edilebilir), env 25.2, EV 0.07-0.15 plato (value head varlığı yeterli).

## 4. λ = 0.1 başlangıç + linear ramp

PPO clip range zaten policy uzaklaşmayı sınırlar; λ ek güvence (ikincil
fren). 5M sonra λ=0 → saf PPO.

λ çok büyük → BC plato'da kalır, improve etmez. λ çok küçük → v12 collapse
tekrar.

## 5. Karar matrisi

| Phase 3 ep_len | Karar |
|---|---|
| ≥ 35 | **Strong win**, Greedy B'ye yaklaştık |
| 30–35 | Win, BC+PPO çalışıyor |
| 27–30 | Marjinal, v12_bc tek başına neredeyse aynı; PPO'nun ekstra hesabı paying off değil |
| **< 27** (BC-only altı) | Hala collapse; MCTS pivot |

Ek kritik: Phase 3 < Phase 2 (25.2) olursa "saf BC" alternatif policy
kategorisinde v12_bc kalır.

## 6. Failure modes

- v12 collapse pattern tekrar (BC weights ilk 1M'de bozulur) → λ artır,
  lr azalt
- BC quality (Phase 2 env eval) çok düşük → β=0.01 ya da separate
  feature extractor branch
- λ > clip_range frenliyor → policy improve etmez, BC plato

## 7. Implementasyon

### Etkilenen dosyalar
- `src/scripts/gen_bc_dataset_v13.py` — mevcut npz'ye MC returns post-process
- `src/scripts/train_bc_v13.py` — dual-loss BC trainer
- `src/ai/bc_anchored_ppo.py` — MaskablePPO subclass + KL anchor
- `src/scripts/train_v13_ppo.py` — Phase 3 trainer (lr/λ schedules + bc_policy bind)
- `configs/ppo_v13_bc_ppo.yaml` — schedules ve hyperparam

### Schedules
```python
def lr_schedule(progress_remaining):
    elapsed = (1.0 - progress_remaining) * 10M
    if elapsed >= 5M: return 1.5e-4
    f = elapsed / 5M
    return 5e-5 + f * (1.5e-4 - 5e-5)

def kl_lambda_schedule(progress_remaining):
    elapsed = (1.0 - progress_remaining) * 10M
    if elapsed >= 5M: return 0.0
    f = elapsed / 5M
    return 0.1 * (1.0 - f)
```

## 8. TB scalar'ları

Yeni:
- `bc_ppo/lambda_current` — λ schedule eğrisi
- `bc_ppo/kl_to_bc_policy` — π'nin BC'den uzaklığı; ideal: ramp boyunca
  düşük (≤0.05), ramp sonunda doğal artış (saf PPO)

Standart (PPO):
- `train/explained_variance` — v12'de 0.74 plato; v13'te BC value ile
  başlasa bile final EV mukayese edilebilir
- `rollout/ep_len_mean` — v12'de ilk 1M 19.19 (collapse); v13'te ≥25
  (BC level) hedef
