# v11_clear_pressure — row/col fill count spatial channels

## 1. Diagnostic motivation

Üç ardışık başarısız ablation + ceiling baseline:

| Run | ep_len mean | açıklama |
|---|---:|---|
| v7_v5reward (line_clear table reward) | 21.1 | **−%6.6** — glass cannon |
| v8_gamma_anneal (γ 0.99→0.997) | 22.6 | %0; max **−%10** |
| v9_capacity (1.5× params) | 21.7 | **−%4**; EV plateau 0.548 |
| **Greedy B (max-LC-potential, 1000 ep)** | **42.7** | scripted heuristic |
| v6b champion | 22.6 | RL şampiyon |

Greedy B = "her valid action için, post-step grid'de 7-cell-dolu satır+
sütun sayısını maximize et" basit heuristic'i 1000 episode'da ortalama
**42.7** ep_len, max **179**, score **318.3**. v6b'nin **1.89× üstünde**.
RL ajan tavanın **%53'ünde**, headroom **+%88.9**.

**Tanı**: v9'un EV plateau'su (capacity ekledik, value function yeni
predictability çıkaramadı) ve Greedy B'nin uçurum açık üstünlüğü, ortak
bir sinyali işaret ediyor: **per-row / per-column fill count**. Bu
bilgi şu anda observation'da YOK. Conv stack her forward'da 8-cell row/
col sum'ını raw grid'den çıkarmak zorunda — conv 3×3 receptive field'da
tek satırın 8 hücresini kapsayamaz, "global pooling-like" bir özellik
çoklu layer ve aşırı parametre gerektirir.

## 2. Schema dump (zorunlu adım)

Mevcut observation key'leri (3 backend'in tümünde birebir aynı —
`encoding.py:188-200`, `jax_env.py:264-282`, `batch_env.py:344-359`):

| key | shape | dtype | anlam |
|---|---|---|---|
| `grid` | (4, 8, 8) | float32 | son 4 frame'in board doluluk |
| `placements` | (3, 8, 8) | float32 | action_mask reshape per tray slot |
| `tray` | (3, 31) | float32 | per-slot piece type one-hot |
| `tray_shapes` | (3, 5, 5) | float32 | per-slot piece footprint |
| `history` | (8,) | int64 | son 8 action ID |
| `meta` | (4,) | float32 | [steps_norm, fill_ratio, n_legal_norm, slots_norm] |

**row_fill / col_fill / fill_count benzeri**: NO. Yakın olan `meta[1] =
fill_ratio` (global skaler). Per-row veya per-col bilgi yok, spatial
form yok.

→ NO-OP DEĞİL. Implementasyon devam.

## 3. Hipotez formalize

`row_fill[r] = grid.row(r).sum() / 8`, `col_fill[c] = grid.col(c).sum() / 8`.
Spatial broadcast iki kanal:
- ch 0: `row_fill_map[r, c] = row_fill[r]`
- ch 1: `col_fill_map[r, c] = col_fill[c]`

Conv 3×3 RF'inde `row_fill_map[r, c-1..c+1] ≈ row_fill[r]` (sabit) →
"hücreyi doldurursam bu satır temizlenir mi" sorusu için tek conv pass
yeterli. Önceki obs'ta bu bilgi `grid` kanallarından %100 türetilebilir
ama 8 cell global sum gerektirir → 3×3 conv kernel ezberleyemez.

## 4. Channel content

- **Normalization**: 0-1 (sum/8). 0-8 raw int yerine 0-1 float32 →
  early-fusion'daki diğer kanallarla (grid bool→float, placements
  bool→float) aynı dağılım, layer norm/init bozulmaz.
- **Broadcast vs scalar+meta tercihi**: meta'ya 16 yeni skaler eklemek
  yerine spatial broadcast yapıyoruz. Sebep: conv stack lokasyon-aware
  reasoning yapabilir ("bu hücreyi placements'tan görüyorum, üstündeki
  satır 7/8 dolu → bu cell'i doldurmak immediate clear"). Scalar
  meta'da bu bilgi placements ile co-localize değil.
- **Frame stack vs current**: sadece **current frame** üzerinden hesap.
  History row/col fill'in önceki state'leri zaten `grid` (4 frame)
  içinde mevcut; clear_pressure tekrarı gereksiz.

## 5. Implementasyon detayları

### Backward-compat: opt-in flag
- env config: `observation.use_clear_pressure: bool` (default False)
- policy_kwargs: `fuse_clear_pressure: bool` (default False)
- Eski v6b/v9 checkpoint'leri ve eski env_config'ler etkilenmez. Kros
  yükleme önlenmiş (eski model 7-channel conv bekler, eski env 6 key
  obs verir; yeni model 9-channel + 7 key bekler, yeni env 7 key verir).

### Etkilenen dosyalar
- `src/env/encoding.py` — `compute_clear_pressure()` helper + `encode_observation` opt-in flag
- `src/env/env.py` — `BlockBlastEnv` cfg.observation.use_clear_pressure okur, observation_space genişletir
- `src/env/batch_env.py` — `BlockBlastBatchEnv` aynı
- `src/env/jax_env.py` — `JaxEnvCfg.use_clear_pressure` field, `cfg_from_yaml` parse, `build_obs` jit-friendly stack
- `src/env/jax_vec_wrapper.py` — observation_space genişlet, `_build_obs_numpy` flag geçir
- `src/ai/policy.py` — `BlockBlastFeatureExtractor.fuse_clear_pressure` flag, in_channels 7→9
- `src/scripts/train.py` — policy_kwargs'tan flag oku
- `configs/env_v11.yaml`, `configs/ppo_v11_clear_pressure.yaml` — yeni configler

## 6. Beklenen etkiler

- **EV son 1M**: 0.548 (v6b) → 0.65+ — value function row/col pressure
  sayesinde immediate clear potential'i kestirebilir
- **ep_len mean (1000 ep)**:
  - ≥ 40 → huge win, observation hipotezi tam onay
  - 30-40 → strong win, yeni şampiyon
  - 25-30 → marjinal-pozitif, planning sınırı yakın
  - 22-25 → hipotez kısmen, scalar in meta varyantı dene
  - < 22 → regresyon, revert, MCTS pivot

## 7. Risk

- Conv input %29 büyür (7→9 ch) — ilk conv weights ~%29 büyür, fps
  etki <%5. Wallclock projeksiyonu ~15 dk (v6b 14:56 ile aynı bant).
- VRAM impact ihmalsiz (rollout buffer dominant, clear_pressure 2 kanal
  toplam <1 MB).
- Eğer hipotez yanlış → training stable kalır ama gain yok →
  sıradaki: connectivity maps (gerçek yeni hesap) veya MCTS planning.

## 8. Karar matrisi → next prompt

| Outcome | Sıradaki yön |
|---|---|
| ep_len ≥ 40 | observation hipotezi onaylandı, ek features (clear-trigger map per-piece, post-step prediction channel) |
| 30..40 | strong; sıradaki: hole connectivity spatial map (count_empty_components broadcast) |
| 25..30 | marjinal; sıradaki: scalar in meta varyantı (16 ek skaler), karşılaştır |
| 22..25 | hipotez kısmen; observation form sorunu, scalar yapı dene |
| < 22 | regresyon; planning bottleneck, MCTS / lookahead 1 |

EV trajectory crosscheck: EV plateau kırılırsa observation hipotezi
onay; kırılmazsa hipotez zayıflar ve planning tarafına ipucu.

## 9. Test stratejisi

- **Manuel sanity**: `compute_clear_pressure(grid)` saf fonksiyon — row 0
  = 7 cell dolu grid → ch 0 [0, :, :] = 7/8 = 0.875 her hücrede.
- **Parity (numpy ↔ jax)**: aynı seed, aynı action sequence, clear_pressure
  byte-equivalent (CPU mode JAX).
- **Smoke**: 100K timesteps, no NaN, ep_len progress > 0, wallclock
  v6b'ye göre +<%10.
- **Determinism**: same seed × 2 → identical trajectory.
