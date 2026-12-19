# v12_bc_then_ppo — Behavioral Cloning bootstrap + PPO fine-tune

## 1. Diagnostic motivation

Dört ardışık improvement attempt:
- v7 (reward shaping) → −%6.6 ep_len (glass cannon)
- v8 (γ horizon) → %0
- v9 (capacity) → −%4 (EV plateau 0.55)
- v11 (clear_pressure obs) → %0 ep_len, EV +%3.7 (sinyal iletildi, policy
  actuation yapamadı)

Ceiling baselines (1000 ep, deterministic seed=12345):
- Random (mask'li): 12.6
- Greedy A (min-island): 20.2
- **Greedy B (max line-clear potential): 42.7** (v6b'nin 1.89×)

v11'in tanısı kritik: clear_pressure spatial form'da verildi, EV hafif
kırıldı (0.558 → 0.579) ve KL/clip stabil kaldı (v9'un agresif update
zıttı), AMA ep_len yatay 22.6. Yani signal ulaştı, **policy bunu actuation'a
dönüştüremedi**. Bottleneck artık representation değil — multi-step
credit assignment / policy search.

Greedy B basit 1-step lookahead heuristic'i ("post-step grid'de en çok
7-cell satır+sütun"). 10M PPO sample'da bu strateji bulunmadı. Nedeni:
exploration on-policy ve survival reward sparse — clear potential
maximize eden trajectory'ler local optima dışında, on-policy gradient
bunlara ulaşamıyor.

## 2. Çözüm: BC bootstrap

Greedy B'yi öğretici (teacher) olarak kullan, policy ağına supervised
loss ile damıt. Ardından PPO ile rafine et: RL holistic optimization
heuristic'in zayıf yerlerini düzeltir (multi-step planning, edge cases).

## 3. BC dataset rationale

- **30K episode** (auto karar; brief 100K önerdi). Greedy B avg 42 step
  → ~1.26M state-action pair. Deep learning için 1M+ standart, BC için
  yeterince zengin. Yetmezse 100K'a yükseltilir.
- **seed=42** (eval seed=12345'ten ayrı) — overfit önlemek için.
- **env_v11 schema** zorunlu: PPO finetune v11 mimarisi (clear_pressure
  obs). Dataset her state'te 7 obs key + action_mask + greedy action
  içerir.

## 4. Loss masking

BC training'de action mask uygulanmazsa policy "yasak" action'lara da
probability assigner; eval'de mask uygulanınca distribution shift olur.

SB3 `MaskableActorCriticPolicy.evaluate_actions(obs, actions, action_masks)`
zaten masked log_prob hesaplar. BC loss:
```
loss = -evaluate_actions(obs, greedy_action, action_masks).log_prob.mean()
```
Mask edilmiş softmax üzerinden cross-entropy. Forbidden action'lara
sıfır olasılık → gradient sızıntısı yok.

## 5. Phase 3 fine-tune: KL + lr ayarları

BC weights distill edilmiş Greedy B davranışı. PPO update'lerin erken
fazda bu davranışı bozmaması için:
- **target_kl: 0.015** (v6b 0.03'ün yarısı) — KL > 0.015 olunca PPO
  mini-batch update'leri durur, policy BC'den uzaklaşmaz
- **learning_rate: 1.5e-4** (v6b 3e-4'ün yarısı) — BC weights üzerinde
  yumuşak adapt
- Diğer hyperparam (clip, ent_coef, gamma, gae_lambda, n_steps,
  batch_size) v6b ile birebir.

10M boyunca bu sabit; lr ramp-up yapılmıyor (auto pragmatik karar; brief
2M sonra 3e-4 önerdi ama ekstra schedule complexity riski).

## 6. Beklenen etkiler

- **BC-only** ep_len ≈ 38-43 (Greedy B match)
- **BC + PPO**: 45-55 (RL geliştirme); Greedy B'yi geçer
- **EV** PPO başlangıcında 0.65+ (BC distillation value learning de
  yapmıyor ama policy strong → return predictability daha iyi)

Failure modes:
- BC fail (ep_len <30): action mask yanlış uygulanmış / dataset bozuk /
  feature mismatch
- Distribution shift (BC+PPO < BC): KL gevşek, lr yüksek; fix: KL daha
  sıkı, lr daha düşük
- BC+PPO plateau (= BC): heuristic objective limit; sıradaki: çok-adım
  beam search teacher

## 7. Karar matrisi

| Senaryo | BC eval | BC+PPO eval | Karar |
|---|---|---|---|
| A | ≥ 38 | ≥ 45 | **huge win**; yeni şampiyon; sıradaki: teacher quality artırma |
| B | ≥ 38 | 38..42 | win, BC plato'su; sıradaki: multi-step lookahead teacher |
| C | ≥ 38 | < BC | distribution shift; KL ↓ + lr ↓ + tekrar dene |
| D | < 30 | — | BC fail; debug data, mask, normalization |

## 8. Implementasyon detayları

### Dataset: `data/bc_greedy_b_30000.npz`
- Tüm 7 obs key + action_mask + action + episode_id + episode_length
- np.savez_compressed, ~150-300 MB tahmini

### Train: `src/scripts/train_bc.py`
- SB3 MaskablePPO build (env_v11 + v11 policy_kwargs)
- Adam lr=3e-4 batch=4096, supervised cross-entropy via evaluate_actions
- Episode-bazlı train/val split (5K episode = 1500 ep gerçek; state-bazlı
  split sızıntı riski)
- Per-epoch: train loss, val loss, val acc; her N epoch (5) env eval
  (200 ep deterministic, hız için brief 1000 yerine 200)
- Stop: val acc ≥ 0.85 OR env eval ep_len ≥ 38 OR 20 epoch
- Save: SB3 zip (PPO finetune `MaskablePPO.load` ile yükleyebilir)

### PPO finetune: `train.py --continue-from models/bc/v12_bc.zip`
- Mevcut `--continue-from` pattern reuse + cfg'teki lr/target_kl/
  clip/ent override (yoksa zip içindeki v6b hyperparam'lar kullanılır)
- v11 environment + v11 policy mimarisi (zip ile uyumlu)
- 10M training, v6b ile aynı donanım, ~17 dk projeksiyonu

## 9. Test stratejisi

- Dataset spot-check: ilk 100 ep manuel, action gerçekten Greedy B
  objective maksimize ediyor mu (already verified by reuse from
  ceiling_baselines.py)
- BC overfitting: train_acc vs val_acc gap < %15
- BC env eval (zorunlu intermediate): 200 ep deterministic seed=12345
- PPO smoke (BC ckpt yüklenmiş): 100K ts'de ep_len initial ≈ BC level,
  düşmesin
