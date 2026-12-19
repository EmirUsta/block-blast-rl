# v8_gamma_anneal — γ linear annealing 0.99 → 0.997

## 1. Motivasyon

Üç başarısız reward shaping ablation'ından (v3 agresif paket, v4b
table+penalty, v7 sade `line_clear_table=[0,2,8,25,60]`) sonra
şampiyon hâlâ `v6b_jax_512x64`. Eval (1000 ep, deterministic seed=12345):

```
ep_len mean=22.6  median=21  max=68
clears/ep=5.28    clears/move=0.2338
```

Reward formülüne dokunma kararı verildi (her shaping tek başına
regresyon getirdi). Bunun yerine **discount horizon'u** uzatmayı test
ediyoruz: terminal cost'un long-horizon'a daha güçlü yansıması.

## 2. Discount math

Terminal `r=-10` reward'ın **present value**'su γ ve uzaklık (n adım)
fonksiyonu olarak:

| n adım önce | γ=0.99   | γ=0.997  | oran (0.997 / 0.99) |
|------------:|---------:|---------:|--------------------:|
| 1           | -9.900   | -9.970   | 1.007×              |
| 5           | -9.510   | -9.851   | 1.036×              |
| 10          | -9.044   | -9.704   | 1.073×              |
| 21 (median) | -8.143   | -9.388   | 1.153×              |
| 50          | -6.050   | -8.605   | 1.422×              |
| 68 (max)    | -5.034   | -8.149   | 1.619×              |
| 100         | -3.660   | -7.405   | 2.023×              |

γ=0.99'da 50 adım öncesi terminal cost'un yarısından azını "görüyor";
γ=0.997'de hâlâ %86'sını görüyor. Hipotez: long-horizon görünürlük
artarsa policy uzun-yaşayan trajectory'leri daha agresif kovalar.

## 3. Annealing rationale

**Neden linear?** Quadratic ya da cosine schedule'lara avantaj
vermeyecek bir tek-değişkenli ablation. Linear en az parametre, en
yorumlanabilir.

**Neden 10M boyunca (full-run)?** Early training'de policy zaten
12-13 step ep_len yapıyor; ortalama trajectory γ=0.99'la rahat
kapsanıyor. γ'yı erken uzatmak gerek yok, ama yetkin policy ortaya
çıktıkça (mid-training) horizon ihtiyacı artar. Linear schedule erken
düşük variance / geç yüksek horizon kompromisini doğal sağlar.

**Neden sabit γ=0.997 ile başlamıyoruz?** Erken training'de value
estimation gürültülü. γ↑ ⇒ effective horizon↑ ⇒ return varyansı↑ ⇒
value_loss patlaması, KL spike, advantage normalize'ın kayması
mümkün. Sabit yüksek γ'yı destekleyen referans: TD3/SAC continuous
control'de yaygın. Ama discrete + sparse shaping'siz survival ortamı
(bizim senaryo) için literatürde guaranteed safe değil.

**Anneal süresi alternatifi (7M + 3M stationary):** İki yaklaşım var:
- (A) `anneal_steps = 10M = total_timesteps`: schedule sonunda tam
  γ=0.997'ye ulaşır, ama policy o γ ile hiç stationary eğitilmez.
- (B) `anneal_steps = 7M`, son 3M sabit γ=0.997: schedule erken biter,
  policy son 3M boyunca tam horizon ile yetkinleşir.

İlk run'da (A) tercih edildi çünkü bu pure-ablation: tek değişken
linear schedule. (B) fallback (decision matrix −%1..−%5 dilimi).
Eğer (A) marjinal sonuç verirse (B) ile sample-efficient horizon
benimsemenin etkisi ölçülebilir.

## 4. GAE compatibility

SB3'te γ iki yerde tutulur (verifikasyon: 2026-05-07,
`stable_baselines3/common/buffers.py`):
- `model.gamma` — algoritma seviyesi
- `model.rollout_buffer.gamma` — `RolloutBuffer.__init__`'te kopyalanır,
  `compute_returns_and_advantage` (L433-434) **buffer'ın kopyasını**
  kullanır

GAE math:
```
delta_t       = r_t + γ * V_{t+1} * (1 - done_t) - V_t
last_gae_lam  = delta_t + γ * λ * (1 - done_t) * last_gae_lam
```

Tek bir rollout boyunca γ sabittir → return hesabı tutarlı. Annealing
**rollout'lar arasında** olur (`_on_rollout_start` callback hook). Bu
yüzden buffer içinde non-stationary γ yok.

`GammaAnnealCallback` her rollout başında **iki** attribute'u senkron
yazar; sadece `model.gamma` güncellenirse buffer kopyası stale kalır
ve return hesabı eski γ kullanır → no-op'a düşer.

## 5. λ=0.95 etkileşimi

GAE'de λ value bias-variance kontrol parametresi. γ↑ ⇒ effective
horizon↑ ⇒ noisy reward bootstrap derinliği↑ ⇒ advantage scale
artabilir.

Beklenen sıralı etki:
1. `train/value_loss` → mid-late training'de hafif artış (1.5-2×)
2. `train/clip_fraction` → advantage scale değişirse normalize
   olamayan dönemlerde yükselebilir
3. `train/approx_kl` → policy update gürültülenirse spike riski
4. `train/explained_variance` → değer fonksiyonu uzun horizon'u
   öğrenmek zorunda kaldığında geçici düşüş, sonra recover

Erken durdurma:
- `approx_kl > 0.05` (5 ardışık rollout) → revert
- `value_loss > 30` (5× v6b mean baseline ~6) → revert

## 6. Beklenen etkiler

**Pozitif senaryo:**
- Long-ep ajan terminal'i uzaktan "görür", riskli yerleştirmeleri
  daha proaktif eler
- ep_len max artar (68 → 80+ ?)
- ep_len mean +%3..+%8 arası
- score takip eder (clears/move değişmemeli — survival policy
  korunmalı)

**Risk senaryosu:**
- Advantage scale şişer → policy collapse (entropy düşüşü hızlanır)
- Value fonksiyonu long-horizon credit assignment'ta kaybolur
- ep_len mean düşer (zayıf return propagasyonu)

## 7. Karar matrisi (10M sonrası 1000-ep eval, seed=12345)

| Δ ep_len mean (vs v6b 22.6) | Karar |
|---:|---|
| ≥ +%3 (≥23.3) | **Yeni şampiyon**: v8 → champion |
| +%1..+%3 (22.83..23.3) | **Marjinal-promising**: 3-seed varyans testine köprü |
| −%1..+%1 (22.37..22.83) | **Marjinal**: v6b kalır (overhead var, kazanç yok) |
| −%1..−%5 (21.47..22.37) | **Fallback**: γ_end=0.995, anneal_steps=7M (3M stationary) |
| < −%5 (<21.47) | **Revert**: horizon hipotezi çürüdü, capacity / history-length ablation'a geç |

clears/move ikincil kriter:
- v8'in clears/move v6b'den >%5 düşerse → policy survival yerine
  başka bir şeye optimize ediyor demektir, ep_len kazanımı bile
  olsa şüpheyle yaklaş

## 8. Fallback parametreleri

A. **Stationary tail** (en muhtemel fallback):
```yaml
gamma_anneal:
  enabled: true
  start: 0.99
  end: 0.997
  steps: 7_000_000      # son 3M sabit 0.997
```

B. **Konservatif end** (γ=0.997 instability gösterirse):
```yaml
gamma_anneal:
  enabled: true
  start: 0.99
  end: 0.995            # 0.997 yerine
  steps: 10_000_000
```

C. **Erken durdurma** (training-time):
- KL > 0.05 ardışık 5 rollout → checkpoint kaydet, çıkar, fallback A
- value_loss > 30 → checkpoint kaydet, çıkar, fallback B

## 9. Implementasyon detayları

- `GammaAnnealCallback` — `src/ai/callbacks.py`, `_on_rollout_start`
  hook (rollout sırasında γ değişmez)
- Config: `configs/ppo_v8_gamma_anneal.yaml` — v6b'nin birebir kopyası
  + `gamma_anneal` bloğu, seed=67
- Train integration: opt-in via config flag (`gamma_anneal.enabled`)
- TB metric: `rollout/gamma_current` her rollout sonu

## 10. Test stratejisi

- Unit (`tests/test_gamma_anneal.py`, 12 test): schedule math (t=0,
  half, full, overshoot, zero-steps, smoke 1%); model.gamma +
  rollout_buffer.gamma senkronu; logger record; on_training_start
  initialize
- 300K sanity: TB rollout/gamma_current görünüyor mu, KL/value_loss
  v6b baseline'a yakın mı
- 10M full + 1000-ep eval (seed=12345)
