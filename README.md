# Avito DS Bootcamp 2027 — Search Ad Ranking (NDCG@10)

Решение тестового задания на **Avito Data Science Bootcamp 2027 (Classic ML + LLM)**: ранжирование объявлений в поисковой выдаче по метрике **NDCG@10** с линейными весами релевантности (`0` — нет действия, `1` — открытие карточки, `3` — контакт с продавцом).

---

## 1. Ключевые инсайты из EDA

- **Объём и временная структура:**
  - `train.csv.gz`: 3,241,272 строки, 95,040 поисковых выдач (`search_id`), дни `0..4`. Активных выдач (с `max(target) > 0`, участвующих в NDCG@10) — **31,292 (32.93%)**.
  - `test.csv.gz`: 979,632 строки, 29,368 поисковых выдач, дни `8..12` (**временной разрыв 3 дня** после train).
- **Распределение таргета:** `0` — 98.07%, `1` (клик) — 1.88%, `3` (контакт) — 0.048%. Контакты почти в 40 раз реже кликов, но дают в 3 раза больший вклад в NDCG@10.
- **Сигнал истории пользователя:** при повторном показе объявления (`user_item_views_7d > 0`) вероятность клика выше в **5x** (`9.34%` vs `1.85%`), а вероятность контакта — в **12.1x** (`0.556%` vs `0.046%`), тогда как `pctr` растёт всего на 28%.
- **Сдвиг временных фичей в тесте:** поскольку история просмотров в `test` заморожена перед днём 8, медиана `user_logcat_hours_since_view` в тесте растёт ровно на `+24` часа каждый день (`24.0 → 49.0 → 73.4 → 96.5 → 119.8` ч), тогда как в `train` она стабильна (`~24` ч). Это компенсируется поправкой `-24 * (day - 8)` на тесте и относительными признаками внутри выдачи.
- **Пересечение train/test:** `category` — 100% (42), `location_id` — 97.5% строк, `query` — 28.1% строк, `item_id` — 11.7% строк.

---

## 2. Инженерия признаков (170 признаков)

1. **Текстовая релевантность `query` ↔ `title`** ([src/text_features.py](src/text_features.py)):
   - Точные и подстрочные совпадения (`exact_match`, `q_in_t`, `t_starts_q`), длины и соотношения слов, наличие маркера `[скрыто]`, совпадение и расхождение чисел (`dig_overlap`, `dig_mismatch` — критично для моделей, размеров, радиусов), совпадение латиницы (бренды).
   - Совпадение по **4-символьным префиксам (стеммам)** для русской морфологии (`stem4_q_cov`, `stem4_jaccard`, `first_q_in_t`, `last_q_in_t`).
   - **Word (1–2)-gram TF-IDF** и **Char_wb (3–5)-gram TF-IDF** косинусная близость (обучаются только на `train`, ловят опечатки и словоформы, например `лепучка`/`липучка`).
2. **Внутригрупповые (listwise) признаки по `search_id`** ([src/features.py](src/features.py)):
   - Ранги, процентильные ранги, z-score, отклонения от max/mean/median/q75/q90 и доли внутри выдачи для `pctr`, `logit(pctr)`, `log(price)`, `log(item_age_days)`, `char_tfidf_cos`, `word_tfidf_cos`, `stem4_q_cov`, а также их взаимодействий (`pctr * char_cos`, `pctr * stem4_cov`).
   - Близость цены объявления к медианной цене просмотров пользователя (`abs_price_vs_user_med`, её ранг и отклонение от минимума/среднего по выдаче).
   - Относительные признаки повторного просмотра и дубликаты цены/заголовка в выдаче.
3. **Контекстные агрегации и утечко-безопасный Target Encoding:**
   - Масштабно-инвариантные статистики по `category`, `location_id`, `query`, `item_id` (`pctr_diff_cat`, `log_price_diff_q`, `pctr_diff_item`).
   - **Leave-One-Day-Out Target Encoding** со сглаживанием для `category`, `location_id`, `query`, `item_id`, включая калибровочный коэффициент `target / pctr` по категории и остаточную релевантность объявления `te_item_resid`. Сырой высококардинальный `location_id` исключён из признаков деревьев, так как константен внутри `search_id` и приводил к переобучению LightGBM.

---

## 3. Валидация и результаты

Используются два уровня валидации без утечек:
1. **Временной Holdout** (обучение: дни `0–2`, валидация: дни `3–4`).
2. **5-Fold Leave-One-Day-Out CV** на всех 5 днях (в каждом фолде target encoding пересчитывается строго по 4 обучающим дням).

Для линейной метрики NDCG@10 (`target / log₂(i + 1)`) во всех ранжирующих моделях выставлен линейный gain (`label_gain=[0, 1, 2, 3]` в LightGBM, `ndcg_exp_gain=False` в XGBoost, `type=Base` в CatBoost).

### Результаты на временном Holdout (дни 3–4, 170 признаков)

| Модель | Objective | Val NDCG@10 (дни 3–4) | Прирост к `pctr` |
|---|---|---:|---:|
| Baseline (`pctr` only) | — | 0.262840 | — |
| LightGBM LambdaRank | `lambdarank` (linear gain) | 0.303195 | +0.040355 |
| XGBoost Ranker | `rank:ndcg` (`ndcg_exp_gain=False`) | 0.309455 | +0.046615 |
| LightGBM Multiclass Expected Gain | `P(1) + 3·P(3)` (all rows) | 0.309801 | +0.046961 |
| LightGBM XENDCG | `rank_xendcg` | 0.310381 | +0.047541 |
| CatBoost QuerySoftMax | `QuerySoftMax` (depth=6) | 0.314582 | +0.051742 |
| CatBoost YetiRank | `YetiRank` (depth=7) | 0.314712 | +0.051872 |
| **Ансамбль (z-score blend по `search_id`)** | **6 моделей** | **0.317429** | **+0.054589** |

*(Итоговые метрики 5-Fold Leave-One-Day-Out CV будут добавлены после завершения финального прогона.)*

---

## 4. Структура репозитория и запуск

```text
├── requirements.txt          # Зависимости
├── src/
│   ├── metrics.py            # Точный расчёт NDCG@10 (с лексикографическим tie-breaking по item_id)
│   ├── text_features.py      # Лексические, стемминговые и word/char TF-IDF признаки
│   └── features.py           # Базовые, внутригрупповые (search_id) признаки и LODO Target Encoding
└── scripts/
    ├── download_data.py      # Скачивание данных с Яндекс.Диска в data/
    ├── eda.py                # Разведочный анализ данных
    ├── train_holdout.py      # Временной holdout (дни 0–2 → дни 3–4)
    ├── train_cv_submit.py    # 5-fold LODO CV обучение, блендинг и упаковка сабмита
    └── blend_and_pack.py     # Объединение сохранённых предсказаний моделей и упаковка для Stepik
```

### Воспроизведение

```bash
# 1. Установка зависимостей (на macOS для LightGBM/XGBoost также требуется brew install libomp)
pip install -r requirements.txt

# 2. Загрузка датасета и pack_submission.py с Яндекс.Диска в папку data/
python3 scripts/download_data.py

# 3. (Опционально) EDA и временной holdout
python3 scripts/eda.py
python3 scripts/train_holdout.py

# 4. Обучение 5-fold LODO CV ансамбля и генерация упакованного сабмита
python3 scripts/train_cv_submit.py --tag v1 --models lgb_lambdarank lgb_xendcg xgb_ndcg cb_yetirank lgb_expected_gain
python3 scripts/train_cv_submit.py --tag v2 --models cb_qsoftmax
python3 scripts/blend_and_pack.py --tag final --files \
    preds_v1_lgb_lambdarank.npz \
    preds_v1_lgb_xendcg.npz \
    preds_v1_xgb_ndcg.npz \
    preds_v1_cb_yetirank.npz \
    preds_v1_lgb_expected_gain.npz \
    preds_v2_cb_qsoftmax.npz
```

Готовый файл для отправки на Stepik сохраняется в `submissions/submission_final_top10.txt`.
