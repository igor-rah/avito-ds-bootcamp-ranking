# Ранжирование объявлений в поиске (Avito DS Bootcamp)

Решение тестового задания на ранжирование объявлений в поисковой выдаче. Целевая метрика — средний **NDCG@10** по выдачам, где было хотя бы одно действие (`target > 0`), с линейным вкладом `target / log2(i + 1)` (`0` — нет действия, `1` — просмотр карточки, `3` — контакт).

## Наблюдения по данным

Основные вещи, которые повлияли на фичи и валидацию (`scripts/eda.py`):

- В `train` 3.24M показов (95k выдач, дни 0–4), в `test` 980k показов (29.4k выдач, дни 8–12). Между train и test разрыв в 3 дня.
- Только 32.9% выдач в `train` содержат хотя бы один клик или контакт (31.3k выдач). Для pairwise/listwise ранжировщиков пустые выдачи дают нулевой градиент, поэтому при обучении ранжирующих моделей их можно отбрасывать без потери качества — это ускоряет обучение примерно в 3 раза. Для pointwise-модели и расчёта target encoding используются все 3.24M строк.
- `target == 3` встречается в 0.048% строк (в ~39 раз реже кликов).
- Если пользователь уже смотрел объявление за последние 7 дней (`user_item_views_7d > 0`), CTR выше в 5 раз (9.34% против 1.85%), а вероятность контакта — в 12 раз (0.556% против 0.046%). При этом `pctr` на таких показах выше лишь на 28%, так что история просмотров даёт сильный дополнительный сигнал.
- В `test` история просмотров зафиксирована перед 8-м днём, поэтому медиана `user_logcat_hours_since_view` линейно растёт на +24 часа каждый день (24 → 49 → 73 → 96 → 120 ч), тогда как в `train` она держится около 24 ч. На тесте вычитаем `(day - 8) * 24` и дополнительно строим относительные признаки внутри выдачи.
- `category` и `location_id` постоянны внутри одной выдачи. Передача `location_id` (1332 значения) как категориального признака в LightGBM приводила к быстрому переобучению на первых 50 итерациях, поэтому сырой `location_id` убран из фичей и заменён на сглаженный out-of-fold target encoding и контекстные статистики.

## Признаки

Всего используется 170 признаков (`src/text_features.py`, `src/features.py`):

- **Текст (`query` / `title`):** точные и подстрочные совпадения, длины, маркер `[скрыто]`, совпадение и несовпадение чисел в запросе и заголовке, совпадение латиницы (бренды/модели), пересечение по 4-символьным префиксам, косинусная близость по word (1–2)-gram и char_wb (3–5)-gram TF-IDF (словари строятся только по `train`).
- **Относительные признаки внутри `search_id`:** ранги, процентили, z-score, разницы с max/mean/median/q75/q90 и доли в выдаче для `pctr`, `logit(pctr)`, `log(price)`, `log(item_age_days)`, текстовых скоров и их произведений (`pctr * char_cos`, `pctr * stem4_cov`). Также добавлены признаки близости цены к медианной цене просмотров пользователя и счётчики повторяющихся цен/заголовков в выдаче.
- **Контекст и Target Encoding:** средние и медианы без таргета по `category`, `location_id`, `query`, `item_id` и leave-one-day-out target encoding со сглаживанием (включая калибровку `target / pctr` по категории и остаток по `item_id`).

## Валидация и модели

Для подбора фичей и гиперпараметров использовался временной сплит (обучение: дни 0–2, валидация: дни 3–4). Финальные предсказания строятся на **5-fold Leave-One-Day-Out CV** по всем 5 дням: в каждом фолде target encoding пересчитывается строго на 4 обучающих днях.

Поскольку в метрике используется линейный gain (`target`), а не `2^target - 1`, во всех ранжировщиках это учтено явно (`label_gain=[0, 1, 2, 3]` в LightGBM, `ndcg_exp_gain=False` в XGBoost, `type=Base` в CatBoost). Перед блендингом скоры каждой модели нормируются z-score внутри `search_id`.

### Временной holdout (дни 0–2 → дни 3–4)

| Модель | Loss / схема | Val NDCG@10 |
|---|---|---:|
| Baseline (`pctr`) | — | 0.262840 |
| LightGBM LambdaRank | `lambdarank` (linear gain) | 0.303195 |
| XGBoost Ranker | `rank:ndcg` (`ndcg_exp_gain=False`) | 0.309455 |
| LightGBM Multiclass | `P(1) + 3 * P(3)` на всех строках | 0.309801 |
| LightGBM XENDCG | `rank_xendcg` | 0.310381 |
| CatBoost QuerySoftMax | `QuerySoftMax` (depth=6) | 0.314582 |
| CatBoost YetiRank | `YetiRank` (depth=7) | 0.314712 |
| **Бленд (z-score по `search_id`)** | **6 моделей** | **0.317429** |

### Финальный ансамбль: 5-fold Leave-One-Day-Out CV (все 5 дней)

| Модель | OOF NDCG@10 (все 5 дней) | OOF NDCG@10 (дни 3–4) | Вес в бленде |
|---|---:|---:|---:|
| Baseline (`pctr`) | 0.274857 | 0.262840 | — |
| LightGBM LambdaRank | 0.317994 | 0.327822 | 0.3159 |
| LightGBM Multiclass (`E[target]`) | 0.318637 | 0.331643 | 0.1391 |
| LightGBM XENDCG | 0.320178 | 0.331306 | 0.0920 |
| XGBoost `rank:ndcg` | 0.320998 | 0.333443 | 0.1025 |
| CatBoost YetiRank (depth=7) | 0.322526 | 0.335362 | 0.3505 |
| **Ансамбль (5 моделей × 5 фолдов)** | **0.323967** | **0.337512** | **1.0000** |

## Структура и запуск

```text
├── requirements.txt
├── src/
│   ├── metrics.py          # NDCG@10
│   ├── text_features.py    # текстовые фичи и TF-IDF
│   └── features.py         # групповые фичи, агрегации, LODO target encoding
└── scripts/
    ├── download_data.py    # загрузка данных с Яндекс.Диска в data/
    ├── eda.py              # базовый анализ данных
    ├── train_holdout.py    # проверка на сплите дни 0–2 -> дни 3–4
    ├── train_cv_submit.py  # 5-fold LODO CV обучение и сохранение предсказаний
    └── blend_and_pack.py   # блендинг сохранённых предсказаний и упаковка
```

### Воспроизведение

```bash
pip install -r requirements.txt
# на macOS для LightGBM/XGBoost понадобится libomp: brew install libomp

python3 scripts/download_data.py
python3 scripts/train_cv_submit.py --tag v1 --models lgb_lambdarank lgb_xendcg xgb_ndcg cb_yetirank lgb_expected_gain
python3 scripts/blend_and_pack.py --tag v1 --files \
    preds_v1_lgb_lambdarank.npz \
    preds_v1_lgb_xendcg.npz \
    preds_v1_xgb_ndcg.npz \
    preds_v1_cb_yetirank.npz \
    preds_v1_lgb_expected_gain.npz
```

Готовый упакованный файл для Stepik сохраняется в `submissions/submission_v1_top10.txt`.
