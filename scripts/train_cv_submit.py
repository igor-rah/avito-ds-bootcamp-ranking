#!/usr/bin/env python3
"""Stage B: 5-Fold Leave-One-Day-Out CV training, OOF blending, and packed submission generation."""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
from catboost import CatBoostRanker, Pool

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features import (
    ARTIFACTS_DIR,
    DATA_DIR,
    add_oof_target_encoding,
    build_base_features,
    get_feature_columns,
)
from src.metrics import compute_ndcg_at_k

SUBMISSIONS_DIR = ROOT / "submissions"


def get_group_lengths(df: pl.DataFrame) -> np.ndarray:
    return df.group_by("search_id", maintain_order=True).len()["len"].to_numpy()


def zscore_by_search(search_ids: np.ndarray, scores: np.ndarray) -> np.ndarray:
    tmp = pl.DataFrame({"search_id": search_ids, "s": scores.astype(np.float64)})
    out = tmp.select(
        (
            (pl.col("s") - pl.col("s").mean().over("search_id"))
            / (pl.col("s").std().over("search_id").fill_null(1.0) + 1e-6)
        ).fill_nan(0.0).fill_null(0.0).alias("z")
    )["z"].to_numpy()
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def train_5fold_all(tag: str, models_to_run: list[str]) -> None:
    t0 = time.time()
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    train_base, test_base = build_base_features(force=False)

    # Identify active rows mask on train_base (sorted by day, search_id, item_id)
    active_df_meta = (
        train_base.filter(pl.col("target").max().over("search_id") > 0)
        .select(["day", "search_id", "item_id", "target", "pctr"])
    )
    oof_days = active_df_meta["day"].to_numpy()
    oof_sid = active_df_meta["search_id"].to_numpy()
    oof_iid = active_df_meta["item_id"].to_numpy()
    oof_y = active_df_meta["target"].to_numpy()
    n_oof = len(active_df_meta)

    test_meta = test_base.select(["search_id", "item_id", "pctr"])
    test_sid = test_meta["search_id"].to_numpy()
    test_iid = test_meta["item_id"].to_numpy()
    n_test = len(test_meta)

    baseline_oof = compute_ndcg_at_k(oof_sid, oof_iid, oof_y, active_df_meta["pctr"].to_numpy())
    print(f"[Baseline] 5-day full OOF pctr NDCG@10: {baseline_oof:.6f}", flush=True)

    # Pre-allocate OOF and test prediction dicts
    oof_preds: dict[str, np.ndarray] = {m: np.zeros(n_oof, dtype=np.float64) for m in models_to_run}
    test_preds: dict[str, np.ndarray] = {m: np.zeros(n_test, dtype=np.float64) for m in models_to_run}

    # Build full-train TE once for test inference (uses all 5 days)
    print("\nPreparing full-train TE test matrix...", flush=True)
    _, test_full_te = add_oof_target_encoding(train_base, test_base, fit_days=[0, 1, 2, 3, 4])
    feat_cols = get_feature_columns(test_full_te)
    cat_cols = [c for c in ["category"] if c in feat_cols]
    X_test_full = test_full_te.select(feat_cols).to_numpy().astype(np.float32)
    del test_full_te
    gc.collect()
    print(f"Features: {len(feat_cols)} | Test shape: {X_test_full.shape}", flush=True)

    # 5-Fold Leave-One-Day-Out CV
    for val_day in range(5):
        fold_t0 = time.time()
        fit_days = [d for d in range(5) if d != val_day]
        print(f"\n================ FOLD val_day={val_day} (fit_days={fit_days}) ================", flush=True)

        train_fe, _ = add_oof_target_encoding(train_base, test_base.head(10), fit_days=fit_days)
        tr_full = train_fe.filter(pl.col("day") != val_day)
        va_full = train_fe.filter(pl.col("day") == val_day)
        del train_fe
        gc.collect()

        tr_act = tr_full.filter(pl.col("target").max().over("search_id") > 0)
        va_act = va_full.filter(pl.col("target").max().over("search_id") > 0)

        X_tr = tr_act.select(feat_cols).to_numpy().astype(np.float32)
        y_tr = tr_act["target"].to_numpy().astype(np.int32)
        g_tr = get_group_lengths(tr_act)

        X_va = va_act.select(feat_cols).to_numpy().astype(np.float32)
        y_va = va_act["target"].to_numpy().astype(np.int32)
        g_va = get_group_lengths(va_act)

        va_sid = va_act["search_id"].to_numpy()
        va_iid = va_act["item_id"].to_numpy()
        oof_idx = np.where(oof_days == val_day)[0]
        assert len(oof_idx) == len(va_act), f"OOF alignment mismatch: {len(oof_idx)} vs {len(va_act)}"

        # --- LightGBM LambdaRank ---
        if "lgb_lambdarank" in models_to_run:
            dtrain = lgb.Dataset(X_tr, label=y_tr, group=g_tr, feature_name=feat_cols, categorical_feature=cat_cols, free_raw_data=False)
            dval = lgb.Dataset(X_va, label=y_va, group=g_va, reference=dtrain, feature_name=feat_cols, categorical_feature=cat_cols, free_raw_data=False)
            params = {
                "objective": "lambdarank",
                "metric": "ndcg",
                "ndcg_eval_at": [10],
                "lambdarank_truncation_level": 10,
                "label_gain": [0, 1, 2, 3],
                "learning_rate": 0.035,
                "num_leaves": 63,
                "min_child_samples": 80,
                "subsample": 0.8,
                "subsample_freq": 1,
                "colsample_bytree": 0.75,
                "reg_alpha": 2.0,
                "reg_lambda": 5.0,
                "cat_smooth": 100.0,
                "n_jobs": 10,
                "random_state": 42 + val_day,
                "verbose": -1,
            }
            m = lgb.train(
                params, dtrain, num_boost_round=1800, valid_sets=[dval],
                callbacks=[lgb.early_stopping(80, verbose=False)],
            )
            pv = m.predict(X_va, num_iteration=m.best_iteration)
            pt = m.predict(X_test_full, num_iteration=m.best_iteration)
            oof_preds["lgb_lambdarank"][oof_idx] = pv
            test_preds["lgb_lambdarank"] += zscore_by_search(test_sid, pt) / 5.0
            print(f"  [lgb_lambdarank] fold {val_day} NDCG@10 = {compute_ndcg_at_k(va_sid, va_iid, y_va, pv):.6f} (iter={m.best_iteration})", flush=True)
            del dtrain, dval, m
            gc.collect()

        # --- LightGBM XENDCG ---
        if "lgb_xendcg" in models_to_run:
            dtrain = lgb.Dataset(X_tr, label=y_tr, group=g_tr, feature_name=feat_cols, categorical_feature=cat_cols, free_raw_data=False)
            dval = lgb.Dataset(X_va, label=y_va, group=g_va, reference=dtrain, feature_name=feat_cols, categorical_feature=cat_cols, free_raw_data=False)
            params = {
                "objective": "rank_xendcg",
                "metric": "ndcg",
                "ndcg_eval_at": [10],
                "lambdarank_truncation_level": 10,
                "label_gain": [0, 1, 2, 3],
                "learning_rate": 0.035,
                "num_leaves": 95,
                "min_child_samples": 100,
                "subsample": 0.8,
                "subsample_freq": 1,
                "colsample_bytree": 0.70,
                "reg_alpha": 3.0,
                "reg_lambda": 8.0,
                "cat_smooth": 100.0,
                "n_jobs": 10,
                "random_state": 142 + val_day,
                "verbose": -1,
            }
            m = lgb.train(
                params, dtrain, num_boost_round=1800, valid_sets=[dval],
                callbacks=[lgb.early_stopping(80, verbose=False)],
            )
            pv = m.predict(X_va, num_iteration=m.best_iteration)
            pt = m.predict(X_test_full, num_iteration=m.best_iteration)
            oof_preds["lgb_xendcg"][oof_idx] = pv
            test_preds["lgb_xendcg"] += zscore_by_search(test_sid, pt) / 5.0
            print(f"  [lgb_xendcg]     fold {val_day} NDCG@10 = {compute_ndcg_at_k(va_sid, va_iid, y_va, pv):.6f} (iter={m.best_iteration})", flush=True)
            del dtrain, dval, m
            gc.collect()

        # --- XGBoost rank:ndcg ---
        if "xgb_ndcg" in models_to_run:
            dtr_xgb = xgb.DMatrix(X_tr, label=y_tr, feature_names=feat_cols)
            dtr_xgb.set_group(g_tr)
            dva_xgb = xgb.DMatrix(X_va, label=y_va, feature_names=feat_cols)
            dva_xgb.set_group(g_va)
            params = {
                "objective": "rank:ndcg",
                "eval_metric": "ndcg@10-",
                "ndcg_exp_gain": False,
                "tree_method": "hist",
                "learning_rate": 0.035,
                "max_depth": 6,
                "min_child_weight": 50,
                "subsample": 0.8,
                "colsample_bytree": 0.75,
                "reg_alpha": 2.0,
                "reg_lambda": 5.0,
                "nthread": 10,
                "seed": 42 + val_day,
            }
            m = xgb.train(
                params, dtr_xgb, num_boost_round=1800,
                evals=[(dva_xgb, "val")], early_stopping_rounds=80, verbose_eval=False,
            )
            pv = m.predict(dva_xgb, iteration_range=(0, m.best_iteration + 1))
            dte_xgb = xgb.DMatrix(X_test_full, feature_names=feat_cols)
            pt = m.predict(dte_xgb, iteration_range=(0, m.best_iteration + 1))
            oof_preds["xgb_ndcg"][oof_idx] = pv
            test_preds["xgb_ndcg"] += zscore_by_search(test_sid, pt) / 5.0
            print(f"  [xgb_ndcg]       fold {val_day} NDCG@10 = {compute_ndcg_at_k(va_sid, va_iid, y_va, pv):.6f} (iter={m.best_iteration})", flush=True)
            del dtr_xgb, dva_xgb, dte_xgb, m
            gc.collect()

        # --- CatBoost YetiRank ---
        if "cb_yetirank" in models_to_run:
            cb_tr = Pool(data=X_tr, label=y_tr.astype(np.float32), group_id=tr_act["search_id"].to_numpy())
            cb_va = Pool(data=X_va, label=y_va.astype(np.float32), group_id=va_sid)
            m = CatBoostRanker(
                loss_function="YetiRank",
                eval_metric="NDCG:top=10;type=Base",
                iterations=2200,
                learning_rate=0.055,
                depth=7,
                l2_leaf_reg=6.0,
                random_seed=42 + val_day,
                thread_count=10,
                verbose=False,
            )
            m.fit(cb_tr, eval_set=cb_va, early_stopping_rounds=120, use_best_model=True)
            pv = m.predict(cb_va)
            pt = m.predict(X_test_full)
            oof_preds["cb_yetirank"][oof_idx] = pv
            test_preds["cb_yetirank"] += zscore_by_search(test_sid, pt) / 5.0
            print(f"  [cb_yetirank]    fold {val_day} NDCG@10 = {compute_ndcg_at_k(va_sid, va_iid, y_va, pv):.6f} (iter={m.get_best_iteration()})", flush=True)
            del cb_tr, cb_va, m
            gc.collect()

        # --- CatBoost QuerySoftMax ---
        if "cb_qsoftmax" in models_to_run:
            cb_tr = Pool(data=X_tr, label=y_tr.astype(np.float32), group_id=tr_act["search_id"].to_numpy())
            cb_va = Pool(data=X_va, label=y_va.astype(np.float32), group_id=va_sid)
            m = CatBoostRanker(
                loss_function="QuerySoftMax",
                eval_metric="NDCG:top=10;type=Base",
                iterations=2200,
                learning_rate=0.05,
                depth=6,
                l2_leaf_reg=6.0,
                random_seed=142 + val_day,
                thread_count=10,
                verbose=False,
            )
            m.fit(cb_tr, eval_set=cb_va, early_stopping_rounds=120, use_best_model=True)
            pv = m.predict(cb_va)
            pt = m.predict(X_test_full)
            oof_preds["cb_qsoftmax"][oof_idx] = pv
            test_preds["cb_qsoftmax"] += zscore_by_search(test_sid, pt) / 5.0
            print(f"  [cb_qsoftmax]    fold {val_day} NDCG@10 = {compute_ndcg_at_k(va_sid, va_iid, y_va, pv):.6f} (iter={m.get_best_iteration()})", flush=True)
            del cb_tr, cb_va, m
            gc.collect()

        # --- LightGBM Multiclass Expected Gain (all rows) ---
        if "lgb_expected_gain" in models_to_run:
            X_tr_full = tr_full.select(feat_cols).to_numpy().astype(np.float32)
            y_tr_cls = np.where(tr_full["target"].to_numpy() == 3, 2, tr_full["target"].to_numpy()).astype(np.int32)
            y_va_cls = np.where(y_va == 3, 2, y_va).astype(np.int32)
            dtr_mc = lgb.Dataset(X_tr_full, label=y_tr_cls, feature_name=feat_cols, categorical_feature=cat_cols, free_raw_data=True)
            dva_mc = lgb.Dataset(X_va, label=y_va_cls, reference=dtr_mc, feature_name=feat_cols, categorical_feature=cat_cols, free_raw_data=True)
            params = {
                "objective": "multiclass",
                "num_class": 3,
                "metric": "multi_logloss",
                "learning_rate": 0.045,
                "num_leaves": 63,
                "min_child_samples": 120,
                "subsample": 0.8,
                "subsample_freq": 1,
                "colsample_bytree": 0.75,
                "reg_alpha": 2.0,
                "reg_lambda": 5.0,
                "cat_smooth": 100.0,
                "n_jobs": 10,
                "random_state": 42 + val_day,
                "verbose": -1,
            }
            m = lgb.train(
                params, dtr_mc, num_boost_round=1200, valid_sets=[dva_mc],
                callbacks=[lgb.early_stopping(60, verbose=False)],
            )
            prob_va = m.predict(X_va, num_iteration=m.best_iteration)
            pv = prob_va[:, 1] + 3.0 * prob_va[:, 2]
            prob_te = m.predict(X_test_full, num_iteration=m.best_iteration)
            pt = prob_te[:, 1] + 3.0 * prob_te[:, 2]
            oof_preds["lgb_expected_gain"][oof_idx] = pv
            test_preds["lgb_expected_gain"] += zscore_by_search(test_sid, pt) / 5.0
            print(f"  [lgb_exp_gain]   fold {val_day} NDCG@10 = {compute_ndcg_at_k(va_sid, va_iid, y_va, pv):.6f} (iter={m.best_iteration})", flush=True)
            del X_tr_full, dtr_mc, dva_mc, m
            gc.collect()

        del tr_full, va_full, tr_act, va_act, X_tr, X_va
        gc.collect()
        print(f"Fold {val_day} finished in {time.time() - fold_t0:.1f}s.", flush=True)

    # Save individual model OOF & test predictions
    print("\n================ 5-FOLD OOF SUMMARY ================", flush=True)
    summary = {"baseline_pctr_oof": baseline_oof, "models": {}}
    z_oofs: dict[str, np.ndarray] = {}
    z_tests: dict[str, np.ndarray] = {}

    for m_name in models_to_run:
        np.savez_compressed(
            ARTIFACTS_DIR / f"preds_{tag}_{m_name}.npz",
            oof=oof_preds[m_name],
            test=test_preds[m_name],
        )
        s_all = compute_ndcg_at_k(oof_sid, oof_iid, oof_y, oof_preds[m_name])
        mask_34 = oof_days >= 3
        s_34 = compute_ndcg_at_k(oof_sid[mask_34], oof_iid[mask_34], oof_y[mask_34], oof_preds[m_name][mask_34])
        summary["models"][m_name] = {"oof_all": s_all, "oof_days34": s_34}
        print(f"  {m_name:20s} | OOF all 5 days: {s_all:.6f} | days 3-4: {s_34:.6f}", flush=True)
        z_oofs[m_name] = zscore_by_search(oof_sid, oof_preds[m_name])
        z_tests[m_name] = zscore_by_search(test_sid, test_preds[m_name])

    # Optimize blend weights on full 5-fold OOF
    names = list(models_to_run)
    Z_oof = np.column_stack([z_oofs[k] for k in names])
    Z_test = np.column_stack([z_tests[k] for k in names])

    best_w = np.ones(len(names)) / len(names)
    best_s = compute_ndcg_at_k(oof_sid, oof_iid, oof_y, np.sum(Z_oof * best_w[None, :], axis=1))
    print(f"\nEqual blend OOF NDCG@10: {best_s:.6f}", flush=True)

    rng = np.random.default_rng(42)
    for _ in range(400):
        w = rng.dirichlet(np.ones(len(names)))
        s = compute_ndcg_at_k(oof_sid, oof_iid, oof_y, np.sum(Z_oof * w[None, :], axis=1))
        if s > best_s:
            best_s = s
            best_w = w
    # Fine-tune around best_w
    for _ in range(200):
        w = np.clip(best_w + rng.normal(0, 0.04, size=len(names)), 0.0, None)
        if w.sum() <= 0:
            continue
        w /= w.sum()
        s = compute_ndcg_at_k(oof_sid, oof_iid, oof_y, np.sum(Z_oof * w[None, :], axis=1))
        if s > best_s:
            best_s = s
            best_w = w

    blend_oof = np.sum(Z_oof * best_w[None, :], axis=1)
    blend_test = np.sum(Z_test * best_w[None, :], axis=1)
    mask_34 = oof_days >= 3
    blend_34 = compute_ndcg_at_k(oof_sid[mask_34], oof_iid[mask_34], oof_y[mask_34], blend_oof[mask_34])
    print(f"Optimized blend OOF NDCG@10: {best_s:.6f} (days 3-4: {blend_34:.6f})", flush=True)
    for n, w in zip(names, best_w):
        print(f"  weight[{n:20s}] = {w:.4f}", flush=True)

    summary["blend_oof_all"] = best_s
    summary["blend_oof_days34"] = blend_34
    summary["blend_weights"] = {n: float(w) for n, w in zip(names, best_w)}
    summary["elapsed_sec"] = round(time.time() - t0, 1)

    with open(ARTIFACTS_DIR / f"cv_summary_{tag}.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Save submission CSV and pack with official pack_submission.py
    sub_csv = SUBMISSIONS_DIR / f"submission_{tag}.csv"
    sub_txt = SUBMISSIONS_DIR / f"submission_{tag}_top10.txt"
    sub_df = pd.DataFrame({"search_id": test_sid, "item_id": test_iid, "score": blend_test})
    assert np.isfinite(sub_df["score"]).all(), "Non-finite scores in submission!"
    sub_df.to_csv(sub_csv, index=False)
    print(f"\nSaved raw submission to {sub_csv} ({len(sub_df):,} rows)", flush=True)

    # Sanity check correlation with pctr
    corr = float(np.corrcoef(blend_test, test_meta["pctr"].to_numpy())[0, 1])
    print(f"Sanity check: corr(blend_score, pctr) = {corr:.4f}", flush=True)

    if sub_txt.exists():
        sub_txt.unlink()
    cmd = [
        sys.executable,
        str(DATA_DIR / "pack_submission.py"),
        str(sub_csv),
        "--candidates",
        str(DATA_DIR / "test.csv.gz"),
        "--output",
        str(sub_txt),
    ]
    subprocess.run(cmd, check=True)
    print(f"Packed submission ready: {sub_txt}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="v1")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["lgb_lambdarank", "lgb_xendcg", "xgb_ndcg", "cb_yetirank", "cb_qsoftmax", "lgb_expected_gain"],
    )
    args = parser.parse_args()
    train_5fold_all(args.tag, args.models)


if __name__ == "__main__":
    main()
