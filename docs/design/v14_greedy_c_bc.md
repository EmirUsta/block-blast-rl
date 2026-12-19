# v14_greedy_c_bc — 2-step lookahead heuristic teacher + clean BC

## 1. v13 öğrenmeleri

- **PPO saturation**: BC+PPO collapse v13'te çözüldü (ep_len 25.2 → 24.8,
  −%1.6; v12'de −%18.5'tu). Ama PPO BC üzerine geliştirme yapamadı:
  rollout ep_len 19.79 → 20.87 (sadece +%5.5 over 9M step, BC start
  25.2'ye ulaşamadı).
- **Tanı**: BC plato'su teacher quality'ye bağlı; PPO survival reward'ı
  altında BC'nin ötesinde gradient sinyali bulamıyor (Greedy B
  davranışı zaten near-optimal under bu reward).
- **Dual-loss BC reddedildi**: β=0.5 policy gradient'i ezdi (val_acc
  0.52, env 22.1). β=0.05 düzeldi (0.59 / 25.2) ama yine v12 single-CE
  BC (0.69 / 27.0) altında.

→ Bu prompt: PPO YOK. Önce **stronger teacher** ile BC quality'i v12'nin
ötesine çıkarmaya odaklan. Sonraki prompt PPO/IQL kararı.

## 2. Greedy C — 2-step lookahead

```
greedy_c_select_action(state):
    for action_1 in valid_actions(state):
        state_1, ncl_1 = simulate(state, action_1)
        score_1 = clear_pressure_obj(state_1, ncl_1)
        if state_1 terminal w.r.t. tray_after:
            total = score_1 - LARGE_PENALTY
        elif tray_after_action_1 empty:
            total = score_1                  # tray refill belirsiz
        else:
            best_2 = max over action_2 in tray_after:
                clear_pressure_obj(simulate(state_1, action_2))
                (terminal action_2 → -LARGE_PENALTY)
            total = score_1 + 0.7 * best_2
    return argmax(total)
```

- **clear_pressure_objective**: Greedy B'nin scoring (immediate clears
  ×10 + 7-cell-near rows/cols ×1)
- **LARGE_PENALTY = 1000**: terminal'i tüm survival opsiyonlarından kötü
  göster
- **DISCOUNT_2 = 0.7**: 2-step belirsiz, hafif azalt
- **Pruning TOP_K=15**: action_1 1-step score'a göre top-15; diğerleri
  sadece 1-step total ile yarışır. 4-5× hızlanma, quality kaybı yok
  (75.0 → 75.9 ölçüldü)

## 3. Computational budget

Pure Python + NumPy `sliding_window_view`:
- 30 ep ölçümü: 13.8s (~75 step/ep, ~6ms/step)
- 1000 ep: ~7-8 dk (eval için OK)
- 5000 ep dataset: ~37 dk (BC için yeterli ~375K state-action)
- 30K ep: ~3.7 saat (auto mode için ambitious)

Auto karar: **5K episode**. v12'de 30K × 42 = 1.26M state idi; 5K × 75 =
375K state. BC için yeterli zenginlik (deep learning standardı 100K+).

## 4. Pipeline farkı v12'den

| Aşama | v12 | v14 |
|---|---|---|
| Teacher | Greedy B (1-step) | **Greedy C (2-step lookahead)** |
| Episode count | 30K | 5K (compute-bounded) |
| State count | 1.26M | ~375K |
| Obs schema | env_v11 | env_v11 (aynı) |
| BC loss | single CE | single CE (aynı) |
| BC training kodu | train_bc.py | train_bc_v14.py (paralel) |

## 5. Karar matrisi

Phase 2 BC env eval (1000 ep deterministic seed=12345):

| ep_len | Karar | Sıradaki |
|---|---|---|
| ≥ 50 | Strong win, Greedy B'yi 1.17× | PPO/IQL finetune dene |
| 40–50 | Win, BC plato yüksek | Capacity / dataset scale-up |
| 35–40 | Marjinal, Greedy C'nin %50-60'ı | Önemli BC quality kayıp; teacher complexity bottleneck |
| 30–35 | Düşük | Greedy C signal complex; observation/policy yetersiz |
| **< 30** | unexpected | Debug (data, mask, normalization) |

Hatırlatma: v12 BC = 27.0 (Greedy B 42.7'nin %63'ü). Eğer v14 BC = 50,
Greedy C 75.3'ün de %66'sı — benzer relative quality, mutlak çok daha
yüksek.

## 6. Risks

- **Greedy C eval <50**: scoring tune gerek; 1000 ep ölçümü ile aşıldı (75.3 ✓)
- **Compute fizibilite**: 30K ep 3.7 saat → 5K seçildi
- **BC distillation ceiling**: %85 val_acc → her hata compound; Greedy C
  75'te iken BC ~50'de tıkanabilir (v12'de 27/42.7 = %63 idi)
- **5K episode yetersizliği**: Eğer val_acc < 0.55 → 30K'a yükselt

## 7. Implementasyon

- `src/policies/greedy_c.py` — saf NumPy, top-K=15 pruning, sliding window
- `src/scripts/eval_greedy_c.py` — 1000 ep deterministic
- `src/scripts/gen_bc_dataset_v14.py` — v12 fork, sadece policy değişti
- `src/scripts/train_bc_v14.py` — v12 BC pipeline'ı paralel (single CE)
- Configs: env_v11.yaml reuse (clear_pressure obs aktif)

## 8. v13 stability fix saklı

v13'ün 3 fix mekanizması (BCAnchoredMaskablePPO, MC returns BC, schedules)
**bu prompt'ta kullanılmıyor** ama korunuyor. Sıradaki prompt'ta PPO/IQL
gündemde gelirse bu fix'ler tekrar devreye girer.

## 9. Test stratejisi

- Greedy C eval (1000 ep): ep_len ≥ 50 (zorunlu eşik) — **ölçüldü 75.3 ✓**
- BC val_acc trajectory + env eval (Phase 2 sonu)
- 1000-ep BC env eval: tüm policy karşılaştırma tablosu
