#!/usr/bin/env python3
"""Блендинг сохранённых 5-fold OOF/test предсказаний и упаковка сабмита для Stepik."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features import ARTIFACTS_DIR, DATA_DIR, build_base_features
from src.metrics import compute_ndcg_at_k, compute_ndcg_fast

SUBMISSIONS_DIR = ROOT / "submissions"


def zscore_by_search(search_ids: np.ndarray, scores: np.ndarray) -> np.ndarray:
    tmp = pl.DataFrame({"search_id": search_ids, "s": scores.astype(np.float64)})
    out = tmp.select(
        (
            (pl.col("s") - pl.col("s").mean().over("search_id"))
            / (pl.col("s").std().over("search_id").fill_null(1.0) + 1e-6)
        ).fill_nan(0.0).fill_null(0.0).alias("z")
    )["z"].to_numpy()
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="final")
    parser.add_argument("--files", nargs="+", required=True, help="List of .npz files in artifacts/")
    args = parser.parse_args()

    train_base, test_base = build_base_features(force=False)
    active_meta = (
        train_base.filter(pl.col("target").max().over("search_id") > 0)
        .select(["day", "search_id", "item_id", "target", "pctr"])
    )
    oof_days = active_meta["day"].to_numpy()
    oof_sid = active_meta["search_id"].to_numpy()
    oof_iid = active_meta["item_id"].to_numpy()
    oof_y = active_meta["target"].to_numpy().astype(np.float64)
    oof_groups = active_meta.group_by("search_id", maintain_order=True).len()["len"].to_numpy()

    test_meta = test_base.select(["search_id", "item_id", "pctr"])
    test_sid = test_meta["search_id"].to_numpy()
    test_iid = test_meta["item_id"].to_numpy()

    names = []
    z_oofs = []
    z_tests = []
    model_scores = {}

    for fpath in args.files:
        p = Path(fpath)
        if not p.is_absolute():
            p = ARTIFACTS_DIR / p
        data = np.load(p)
        name = p.stem.replace("preds_", "")
        oof = data["oof"]
        test = data["test"]
        s_all = compute_ndcg_fast(oof_groups, oof_y, oof)
        m34 = oof_days >= 3
        s_34 = compute_ndcg_at_k(oof_sid[m34], oof_iid[m34], oof_y[m34], oof[m34])
        print(f"Loaded {name:28s} | OOF all: {s_all:.6f} | days 3-4: {s_34:.6f}", flush=True)
        model_scores[name] = {"oof_all": s_all, "oof_days34": s_34}
        names.append(name)
        z_oofs.append(zscore_by_search(oof_sid, oof))
        z_tests.append(zscore_by_search(test_sid, test))

    Z_oof = np.column_stack(z_oofs)
    Z_test = np.column_stack(z_tests)

    best_w = np.ones(len(names)) / len(names)
    best_s = compute_ndcg_fast(oof_groups, oof_y, np.sum(Z_oof * best_w[None, :], axis=1))
    print(f"\nEqual z-score blend ({len(names)} models) OOF NDCG@10: {best_s:.6f}", flush=True)

    rng = np.random.default_rng(42)
    for _ in range(300):
        w = rng.dirichlet(np.ones(len(names)))
        s = compute_ndcg_fast(oof_groups, oof_y, np.sum(Z_oof * w[None, :], axis=1))
        if s > best_s:
            best_s = s
            best_w = w
    for _ in range(200):
        w = np.clip(best_w + rng.normal(0, 0.03, size=len(names)), 0.0, None)
        if w.sum() <= 0:
            continue
        w /= w.sum()
        s = compute_ndcg_fast(oof_groups, oof_y, np.sum(Z_oof * w[None, :], axis=1))
        if s > best_s:
            best_s = s
            best_w = w

    blend_oof = np.sum(Z_oof * best_w[None, :], axis=1)
    blend_test = np.sum(Z_test * best_w[None, :], axis=1)

    # Exact verification with lexicographic item_id tie-breaking
    exact_all = compute_ndcg_at_k(oof_sid, oof_iid, oof_y, blend_oof)
    m34 = oof_days >= 3
    exact_34 = compute_ndcg_at_k(oof_sid[m34], oof_iid[m34], oof_y[m34], blend_oof[m34])

    print(f"\nOptimized blend exact OOF NDCG@10: {exact_all:.6f} (days 3-4: {exact_34:.6f})", flush=True)
    for n, w in zip(names, best_w):
        print(f"  weight[{n:28s}] = {w:.4f}", flush=True)

    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    sub_csv = SUBMISSIONS_DIR / f"submission_{args.tag}.csv"
    sub_txt = SUBMISSIONS_DIR / f"submission_{args.tag}_top10.txt"
    sub_df = pd.DataFrame({"search_id": test_sid, "item_id": test_iid, "score": blend_test})
    assert np.isfinite(sub_df["score"]).all(), "Non-finite scores!"
    sub_df.to_csv(sub_csv, index=False)

    corr = float(np.corrcoef(blend_test, test_meta["pctr"].to_numpy())[0, 1])
    print(f"corr(blend, pctr) = {corr:.4f}", flush=True)

    if sub_txt.exists():
        sub_txt.unlink()
    subprocess.run(
        [
            sys.executable,
            str(DATA_DIR / "pack_submission.py"),
            str(sub_csv),
            "--candidates",
            str(DATA_DIR / "test.csv.gz"),
            "--output",
            str(sub_txt),
        ],
        check=True,
    )

    with open(ARTIFACTS_DIR / f"blend_summary_{args.tag}.json", "w") as f:
        json.dump(
            {
                "models": model_scores,
                "blend_oof_all": exact_all,
                "blend_oof_days34": exact_34,
                "weights": {n: float(w) for n, w in zip(names, best_w)},
                "corr_pctr": corr,
            },
            f,
            indent=2,
        )
    print(f"Packed submission ready: {sub_txt}", flush=True)


if __name__ == "__main__":
    main()
