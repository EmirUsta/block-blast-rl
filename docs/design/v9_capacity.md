# v9_capacity — representation capacity ablation

## 1. Diagnostic motivation

İki ardışık ablation başarısız:
- **v7_v5reward** (line_clear_table soft, [0,2,8,25,60]): −%6.6 ep_len,
  glass cannon. Reward shaping survival'a fayda olsa bile policy
  davranışını bozdu.
- **v8_gamma_anneal** (γ 0.99→0.997, linear 10M): %0 ep_len, max −%10.
  Horizon uzaltma terminal cost'u uzaktan görünür yaptı ama
  +1/step survival reward'ı dominant kaldı, policy değişmedi.

Ortak tema: **reward signal ve discount horizon bottleneck değil**.
Policy mevcut sinyalden çıkarabileceği kadarını çıkarmış. Sıradaki
şüpheli: **representation capacity** — feature extractor 256-dim ve
SB3 default MLP heads (`[64, 64]`) ile policy mevcut input'tan
extract ettiği optimum'a ulaşmış olabilir.

## 2. Parametre değişikliği

### Mevcut (v6b)
- `features_dim=256` → head: `Linear(240→256) + Linear(256→256)` = ~127K
- SB3 default `net_arch=dict(pi=[64,64], vf=[64,64])` → MlpExtractor
  `Linear(256→64) + Linear(64→64)` her head başına = ~21K × 2 + heads

**Toplam trainable params (test ölçümü)**: 347,521

### v9
- `features_dim=384` → head: `Linear(240→384) + Linear(384→384)` = ~240K
- `net_arch=dict(pi=[128,128], vf=[128,128])` → `Linear(384→128) +
  Linear(128→128)` her head başına = ~66K × 2 + heads

**Toplam trainable params (test ölçümü)**: 563,137 → **+%62** (oran 1.62×)

İç encoder boyutları (grid_proj=128, tray_proj=64, history_proj=32,
meta_proj=16) **sabit** kaldı — concat 240 değişmedi. Sadece head MLP +
policy/value MLP genişledi. "Sadece dim scaling" kuralına uyumlu.

## 3. GPU headroom & wallclock projection

- v6b mevcut: ~%30 GPU util, ~6 GB serbest VRAM, fps ~11,500, wallclock
  10M ≈ 14:56
- v9 (+%62 params): forward+backward 1.5-1.7× compute. Önemli kısmı
  PPO update; rollout collect dominant olmadığı için (env CPU/GPU
  asenkron) wallclock projection ~17-22 dakika.
- VRAM: forward+backward + Adam state (2×params) + grad. 563K param
  ≈ 4.5 MB activations + 4.5 MB optimizer state + grad → toplam <50 MB.
  Önemsiz; rollout buffer (~32K × obs_dim float32 ~700 MB) dominant,
  bu da v6b ile aynı.

## 4. Risk değerlendirmesi

### Overfitting
- 10M sample @ 563K param → ~17.7 sample/param. Standart on-policy PPO
  rejimi (replay yok, her sample once görülür). Overfit riski düşük.
- Capacity artışı value/policy variance'ı yükseltir → KL spike riski
  hafif artar; lr/clip dokunulmaz, çünkü tek değişken kuralı.

### Optimization
- Adam lr=3e-4 büyük ağlar için tipik olarak yeterli; transformer
  öncesi ~M parametre rejiminde hâlâ standart. Riski v6b ile karşılaştırma
  ölçmek için bu run'da DOKUNMAYACAĞIZ. Eğer eğitim diverge ederse
  (KL>0.05 ardışık veya value_loss>30) lr halve diagnostic re-test.

### Wallclock
- Hedef: <30 dk. 17-22 dk projeksiyonu güvenli aralıkta.

## 5. Karar matrisi (10M sonrası 1000-ep eval, seed=12345)

| Δ ep_len mean (vs v6b 22.6) | Karar | Sıradaki adım |
|---:|---|---|
| ≥ +%5 (≥23.7) | **Yeni şampiyon** | v9 → champion; capacity scaling onaylı; daha büyük (768) test edilebilir |
| +%2..+%5 (23.05..23.7) | **Marjinal-promising** | 3-seed varyans testine köprü; tek-seed sinyal mi gürültü mü |
| −%2..+%2 (22.15..23.05) | **MARJINAL** | v6b kalır — %62 compute artışı %2 ep_len kazancını compense etmez |
| −%2..−%5 stable (21.47..22.15) | **Capacity bottleneck DEĞİL** | observation enrichment prompt: lookahead, piece-pair fitness, frame_stack artırma |
| < −%5 (<21.47) | **Optimization issue** | lr 3e-4 → 1.5e-4 tek-run diagnostic re-test |

### clears/move ikincil filtre
- v6b 0.2338. v9 +%5 ep_len gösterse bile clears/move <%5 düşerse
  policy survival yerine başka şeye optimize ediyor → şüpheyle yaklaş.

## 6. Diagnostic değer — outcome → next prompt

Bu ablation **diagnostic**: hipotez doğrulansa bile, çürütülse bile
sonraki adımı belirler.

| Outcome | Yorum | Sıradaki ablation |
|---|---|---|
| Şampiyon (+%5+) | Capacity gerçekten bottleneck'ti | features_dim=512 + cnn_channels=[64,128] keşif |
| Marjinal-promising (+%2..%5) | Sinyal var ama tek-seed teyitsiz | 3-seed varyans v9 + v6b paralel |
| Marjinal (−%2..+%2) | Capacity bottleneck değil; her halükarda overhead | observation enrichment (board features, lookahead) |
| Stable regression (−%2..−%5) | Daha büyük ağ daha kötü öğreniyor (sample efficiency düştü) | lr halve diagnostic OR observation enrichment |
| Severe regression (<−%5) | Optimizasyon sorunu | lr halve veya clip_range artır |

### explained_variance bonus diagnostic
- v6b son 1M ortalama EV ≈ 0.55-0.60. v9'da:
  - **EV arttı + ep_len arttı** → capacity → daha iyi value → daha iyi
    advantage → policy improvement (beklenen kazanım yolu)
  - **EV arttı + ep_len yatay** → value bottleneck'ti, policy
    bottleneck DEĞİL. Sıradaki: exploration (entropy schedule veya
    KL constraint gevşetme)
  - **EV yatay** → capacity downstream'e ulaşmadı; optimization issue

### clip_fraction trajectory
- v6b son 1M ortalama clip_fraction ≈ 0.030-0.060. v9'da:
  - clip_fraction artarsa → policy update agresifleşti, capacity
    advantage scale'i büyüttü → clip range adayı (0.2 → 0.25)
  - sabit/azalırsa → policy update sağlıklı, optimization değil

## 7. Implementasyon detayları

- Config: `configs/ppo_v9_capacity.yaml` — v6b'nin birebir kopyası +
  iki değişiklik (features_dim, net_arch). seed=71.
- Train: `train.py`'a `net_arch` opt-in eklendi (config'te yoksa SB3
  default; v6b/eski runlar etkilenmez).
- Reward formülü, env config, callback'ler v6b ile aynı.
- v8 gamma_anneal callback **devre dışı**: v9'da γ sabit 0.99.
  Tek değişken kuralı + v8 sonuçsuzluğu nedeniyle entegre etmiyoruz.

## 8. Test stratejisi

- Param count (`tests/test_v9_param_count.py`, 3 test): v6b 347,521 ↔
  v9 563,137 oran 1.62× ([1.4, 2.2] içinde).
- 10M full + 1000-ep eval (seed=12345 deterministic).

## 9. Sıradaki ablation öncelikleri (diagnostic'e göre)

1. **Capacity onaylanırsa**: features_dim=512, cnn_channels=[64,128]
2. **Capacity bottleneck değilse**: observation enrichment
   - per-piece fitness scalar (her parça en uzun yerleştirilebilir
     placement count)
   - lookahead 1 (next-tray peek)
   - frame_stack 4 → 8
3. **Optimization issue**: lr/clip ablation
