#!/usr/bin/env python3
"""Stage A: Temporal holdout validation (train days 0-2, val days 3-4) across diverse rankers."""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import xgboost as xgb
from catboost import CatBoostRanker, Pool
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features import (
    ARTIFACTS_DIR,
    add_oof_target_encoding,
    build_base_features,
    get_feature_columns,
)
from src.metrics import compute_ndcg_at_k


def filter_active_searches(df: pl.DataFrame) -> pl.DataFrame:
    """Keep only searches with max(target) > 0 (zero-target searches have zero ranker gradient)."""
    return df.filter(pl.col("target").max().over("search_id") > 0)


def get_group_lengths(df: pl.DataFrame) -> np.ndarray:
    """Compute contiguous group lengths for already-sorted (day, search_id) DataFrame."""
    return df.group_by("search_id", maintain_order=True).len()["len"].to_numpy()


def zscore_by_search(search_ids: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Per-search z-score normalization for blending rankers with different scales."""
    tmp = pl.DataFrame({"search_id": search_ids, "s": scores.astype(np.float64)})
    out = tmp.select(
        (
            (pl.col("s") - pl.col("s").mean().over("search_id"))
            / (pl.col("s").std().over("search_id").fill_null(1.0) + 1e-6)
        ).fill_nan(0.0).fill_null(0.0).alias("z")
    )["z"].to_numpy()
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def main() -> None:
    t0 = time.time()
    train_base, test_base = build_base_features(force=False)

    print("\nAdding leakage-free TE (fit_days=[0, 1, 2])...", flush=True)
    train_fe, _ = add_oof_target_encoding(train_base, test_base.head(100), fit_days=[0, 1, 2])
    del test_base
    gc.collect()

    feat_cols = get_feature_columns(train_fe)
    cat_cols = [c for c in ["category"] if c in feat_cols]
    print(f"Total features: {len(feat_cols)} (categoricals: {cat_cols})", flush=True)

    tr_full = train_fe.filter(pl.col("day") <= 2)
    va_full = train_fe.filter(pl.col("day") >= 3)
    del train_fe
    gc.collect()

    # Active searches only for rankers & evaluation (exact same NDCG@10)
    tr_act = filter_active_searches(tr_full)
    va_act = filter_active_searches(va_full)
    print(
        f"Train full: {len(tr_full):,} | Train active: {len(tr_act):,} | Val active: {len(va_act):,}",
        flush=True,
    )

    va_sid = va_act["search_id"].to_numpy()
    va_iid = va_act["item_id"].to_numpy()
    va_y = va_act["target"].to_numpy()
    va_pctr = va_act["pctr"].to_numpy()
    baseline_ndcg = compute_ndcg_at_k(va_sid, va_iid, va_y, va_pctr)
    print(f"\n[Baseline] pctr-only Val NDCG@10 (days 3-4): {baseline_ndcg:.6f}", flush=True)

    # Convert active splits to float32 numpy for fast training
    X_tr = tr_act.select(feat_cols).to_numpy().astype(np.float32)
    y_tr = tr_act["target"].to_numpy().astype(np.int32)
    g_tr = get_group_lengths(tr_act)

    X_va = va_act.select(feat_cols).to_numpy().astype(np.float32)
    y_va = va_act["target"].to_numpy().astype(np.int32)
    g_va = get_group_lengths(va_act)

    cat_idx = [feat_cols.index(c) for c in cat_cols]
    preds: dict[str, np.ndarray] = {}
    scores: dict[str, float] = {"baseline_pctr": baseline_ndcg}

    # --- 1. LightGBM LambdaRank (exact linear gain [0, 1, 2, 3]) ---
    print("\n--- Training Model 1: LightGBM LambdaRank (linear gain) ---", flush=True)
    dtrain = lgb.Dataset(X_tr, label=y_tr, group=g_tr, feature_name=feat_cols, categorical_feature=cat_cols, free_raw_data=False)
    dval = lgb.Dataset(X_va, label=y_va, group=g_va, reference=dtrain, feature_name=feat_cols, categorical_feature=cat_cols, free_raw_data=False)

    params_lgb_lr = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [10],
        "lambdarank_truncation_level": 10,
        "label_gain": [0, 1, 2, 3],
        "learning_rate": 0.04,
        "num_leaves": 63,
        "min_child_samples": 80,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.75,
        "reg_alpha": 2.0,
        "reg_lambda": 5.0,
        "cat_smooth": 100.0,
        "n_jobs": 10,
        "random_state": 42,
        "verbose": -1,
    }
    m_lgb_lr = lgb.train(
        params_lgb_lr,
        dtrain,
        num_boost_round=1500,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(100)],
    )
    p_lgb_lr = m_lgb_lr.predict(X_va, num_iteration=m_lgb_lr.best_iteration)
    s_lgb_lr = compute_ndcg_at_k(va_sid, va_iid, va_y, p_lgb_lr)
    preds["lgb_lambdarank"] = p_lgb_lr
    scores["lgb_lambdarank"] = s_lgb_lr
    print(f"[Model 1] LightGBM LambdaRank Val NDCG@10: {s_lgb_lr:.6f} (best_iter={m_lgb_lr.best_iteration})", flush=True)

    # Print top 25 features by gain
    imp = sorted(zip(feat_cols, m_lgb_lr.feature_importance(importance_type="gain")), key=lambda x: -x[1])
    print("Top 25 features (gain):", flush=True)
    for name, val in imp[:25]:
        print(f"  {name:35s}: {val:12.1f}", flush=True)

    # --- 2. LightGBM Rank XENDCG (listwise cross-entropy NDCG) ---
    print("\n--- Training Model 2: LightGBM Rank XENDCG ---", flush=True)
    params_lgb_xe = dict(params_lgb_lr)
    params_lgb_xe["objective"] = "rank_xendcg"
    params_lgb_xe["random_state"] = 102
    params_lgb_xe["num_leaves"] = 95
    m_lgb_xe = lgb.train(
        params_lgb_xe,
        dtrain,
        num_boost_round=1500,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(100)],
    )
    p_lgb_xe = m_lgb_xe.predict(X_va, num_iteration=m_lgb_xe.best_iteration)
    s_lgb_xe = compute_ndcg_at_k(va_sid, va_iid, va_y, p_lgb_xe)
    preds["lgb_xendcg"] = p_lgb_xe
    scores["lgb_xendcg"] = s_lgb_xe
    print(f"[Model 2] LightGBM XENDCG Val NDCG@10: {s_lgb_xe:.6f} (best_iter={m_lgb_xe.best_iteration})", flush=True)
    del dtrain, dval
    gc.collect()

    # --- 3. XGBoost rank:ndcg (exact linear gain: ndcg_exp_gain=False) ---
    print("\n--- Training Model 3: XGBoost rank:ndcg (linear gain) ---", flush=True)
    dtr_xgb = xgb.DMatrix(X_tr, label=y_tr, feature_names=feat_cols)
    dtr_xgb.set_group(g_tr)
    dva_xgb = xgb.DMatrix(X_va, label=y_va, feature_names=feat_cols)
    dva_xgb.set_group(g_va)

    params_xgb = {
        "objective": "rank:ndcg",
        "eval_metric": "ndcg@10-",
        "ndcg_exp_gain": False,
        "tree_method": "hist",
        "learning_rate": 0.04,
        "max_depth": 6,
        "min_child_weight": 50,
        "subsample": 0.8,
        "colsample_bytree": 0.75,
        "reg_alpha": 2.0,
        "reg_lambda": 5.0,
        "nthread": 10,
        "seed": 42,
    }
    m_xgb = xgb.train(
        params_xgb,
        dtr_xgb,
        num_boost_round=1500,
        evals=[(dva_xgb, "val")],
        early_stopping_rounds=80,
        verbose_eval=100,
    )
    p_xgb = m_xgb.predict(dva_xgb, iteration_range=(0, m_xgb.best_iteration + 1))
    s_xgb = compute_ndcg_at_k(va_sid, va_iid, va_y, p_xgb)
    preds["xgb_ndcg"] = p_xgb
    scores["xgb_ndcg"] = s_xgb
    print(f"[Model 3] XGBoost rank:ndcg Val NDCG@10: {s_xgb:.6f} (best_iter={m_xgb.best_iteration})", flush=True)
    del dtr_xgb, dva_xgb
    gc.collect()

    # --- 4. CatBoost YetiRank (symmetric oblivious trees, depth=7) ---
    print("\n--- Training Model 4: CatBoost YetiRank (depth=7) ---", flush=True)
    tr_gid = tr_act["search_id"].to_numpy()
    va_gid = va_act["search_id"].to_numpy()
    cb_tr = Pool(data=X_tr, label=y_tr.astype(np.float32), group_id=tr_gid)
    cb_va = Pool(data=X_va, label=y_va.astype(np.float32), group_id=va_gid)

    m_cb = CatBoostRanker(
        loss_function="YetiRank",
        eval_metric="NDCG:top=10;type=Base",
        iterations=2200,
        learning_rate=0.055,
        depth=7,
        l2_leaf_reg=6.0,
        random_seed=42,
        thread_count=10,
        verbose=250,
    )
    m_cb.fit(cb_tr, eval_set=cb_va, early_stopping_rounds=120, use_best_model=True)
    p_cb = m_cb.predict(cb_va)
    s_cb = compute_ndcg_at_k(va_sid, va_iid, va_y, p_cb)
    preds["cb_yetirank"] = p_cb
    scores["cb_yetirank"] = s_cb
    print(f"[Model 4] CatBoost YetiRank Val NDCG@10: {s_cb:.6f} (best_iter={m_cb.get_best_iteration()})", flush=True)

    # --- 4b. CatBoost QuerySoftMax (listwise softmax loss, depth=6) ---
    print("\n--- Training Model 4b: CatBoost QuerySoftMax ---", flush=True)
    m_cbq = CatBoostRanker(
        loss_function="QuerySoftMax",
        eval_metric="NDCG:top=10;type=Base",
        iterations=2200,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=6.0,
        random_seed=142,
        thread_count=10,
        verbose=250,
    )
    m_cbq.fit(cb_tr, eval_set=cb_va, early_stopping_rounds=120, use_best_model=True)
    p_cbq = m_cbq.predict(cb_va)
    s_cbq = compute_ndcg_at_k(va_sid, va_iid, va_y, p_cbq)
    preds["cb_qsoftmax"] = p_cbq
    scores["cb_qsoftmax"] = s_cbq
    print(f"[Model 4b] CatBoost QuerySoftMax Val NDCG@10: {s_cbq:.6f} (best_iter={m_cbq.get_best_iteration()})", flush=True)
    del cb_tr, cb_va
    gc.collect()

    # --- 5. LightGBM Multiclass Expected Gain E[target] = P(1) + 3*P(3) on ALL rows ---
    print("\n--- Training Model 5: LightGBM Multiclass Expected Gain (all rows) ---", flush=True)
    X_tr_full = tr_full.select(feat_cols).to_numpy().astype(np.float32)
    # Map target {0, 1, 3} -> class {0, 1, 2}
    y_tr_cls = np.where(tr_full["target"].to_numpy() == 3, 2, tr_full["target"].to_numpy()).astype(np.int32)
    y_va_cls = np.where(va_y == 3, 2, va_y).astype(np.int32)

    dtr_mc = lgb.Dataset(X_tr_full, label=y_tr_cls, feature_name=feat_cols, categorical_feature=cat_cols, free_raw_data=True)
    dva_mc = lgb.Dataset(X_va, label=y_va_cls, reference=dtr_mc, feature_name=feat_cols, categorical_feature=cat_cols, free_raw_data=True)
    params_mc = {
        "objective": "multiclass",
        "num_class": 3,
        "metric": "multi_logloss",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.75,
        "reg_alpha": 2.0,
        "reg_lambda": 5.0,
        "cat_smooth": 100.0,
        "n_jobs": 10,
        "random_state": 42,
        "verbose": -1,
    }
    m_mc = lgb.train(
        params_mc,
        dtr_mc,
        num_boost_round=1000,
        valid_sets=[dva_mc],
        callbacks=[lgb.early_stopping(60, verbose=False), lgb.log_evaluation(100)],
    )
    prob_va = m_mc.predict(X_va, num_iteration=m_mc.best_iteration)
    p_mc = prob_va[:, 1] + 3.0 * prob_va[:, 2]
    s_mc = compute_ndcg_at_k(va_sid, va_iid, va_y, p_mc)
    preds["lgb_expected_gain"] = p_mc
    scores["lgb_expected_gain"] = s_mc
    print(f"[Model 5] LightGBM Expected Gain Val NDCG@10: {s_mc:.6f} (best_iter={m_mc.best_iteration})", flush=True)

    # --- Blend evaluation (per-search z-score normalized) ---
    print("\n=== ENSEMBLE BLEND EVALUATION ===", flush=True)
    z_preds = {k: zscore_by_search(va_sid, v) for k, v in preds.items()}
    names = list(z_preds.keys())

    # Equal blend
    p_eq = sum(z_preds[k] for k in names) / len(names)
    s_eq = compute_ndcg_at_k(va_sid, va_iid, va_y, p_eq)
    scores["blend_equal"] = s_eq
    print(f"Equal z-score blend ({len(names)} models): {s_eq:.6f}", flush=True)

    # Coordinate search for blend weights (non-negative, sum to 1)
    best_w = np.ones(len(names)) / len(names)
    best_s = s_eq
    Z = np.column_stack([z_preds[k] for k in names])
    rng = np.random.default_rng(42)
    for _ in range(300):
        w = rng.dirichlet(np.ones(len(names)))
        s = compute_ndcg_at_k(va_sid, va_iid, va_y, Z @ w)
        if s > best_s:
            best_s = s
            best_w = w
    scores["blend_weighted"] = best_s
    print(f"Weighted z-score blend: {best_s:.6f}", flush=True)
    for n, w in zip(names, best_w):
        print(f"  weight[{n:20s}] = {w:.4f}", flush=True)

    out_path = ARTIFACTS_DIR / "holdout_results.json"
    with open(out_path, "w") as f:
        json.dump(
            {
                "scores": scores,
                "weights": {n: float(w) for n, w in zip(names, best_w)},
                "top_features": imp[:40],
                "elapsed_sec": round(time.time() - t0, 1),
            },
            f,
            indent=2,
        )
    print(f"\nSaved holdout results to {out_path} (total elapsed {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
