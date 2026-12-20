#!/usr/bin/env python3
"""Quick comprehensive EDA for Avito DS Bootcamp Search Ranking."""

from pathlib import Path
import sys
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.metrics import compute_ndcg_at_k

DATA_DIR = ROOT / "data"


def main() -> None:
    print("Loading train and test with polars...")
    train = pl.read_csv(DATA_DIR / "train.csv.gz", infer_schema_length=10000)
    test = pl.read_csv(DATA_DIR / "test.csv.gz", infer_schema_length=10000)

    print(f"\n=== SHAPES ===")
    print(f"train: {train.shape}")
    print(f"test:  {test.shape}")

    print(f"\n=== SCHEMA ===")
    for col, dtype in train.schema.items():
        tr_null = train[col].null_count() / len(train) * 100
        te_null = test[col].null_count() / len(test) * 100 if col in test.columns else -1
        print(f"  {col:35s} {str(dtype):12s} | train_null={tr_null:5.2f}% | test_null={te_null:5.2f}%")

    print(f"\n=== TARGET DISTRIBUTION ===")
    print(train.group_by("target").agg(pl.len().alias("cnt"), (pl.len() / len(train) * 100).alias("pct")).sort("target"))

    print(f"\n=== DAYS ===")
    print("Train days:")
    print(
        train.group_by("day")
        .agg(
            pl.len().alias("rows"),
            pl.col("search_id").n_unique().alias("searches"),
            (pl.col("target") == 1).mean().alias("p_click"),
            (pl.col("target") == 3).mean().alias("p_contact"),
            pl.col("target").mean().alias("mean_target"),
        )
        .sort("day")
    )
    print("Test days:")
    print(
        test.group_by("day")
        .agg(
            pl.len().alias("rows"),
            pl.col("search_id").n_unique().alias("searches"),
            pl.col("pctr").mean().alias("mean_pctr"),
        )
        .sort("day")
    )

    print(f"\n=== GROUP SIZES (search_id) ===")
    tr_g = train.group_by("search_id").agg(pl.len().alias("n"), pl.col("target").max().alias("max_t"))
    te_g = test.group_by("search_id").agg(pl.len().alias("n"))
    print(f"Train searches: {len(tr_g):,}, active (max_target>0): {(tr_g['max_t'] > 0).sum():,} ({(tr_g['max_t'] > 0).mean()*100:.2f}%)")
    print(f"Train group size quantiles: min={tr_g['n'].min()}, p25={tr_g['n'].quantile(0.25)}, med={tr_g['n'].median()}, p75={tr_g['n'].quantile(0.75)}, p95={tr_g['n'].quantile(0.95)}, max={tr_g['n'].max()}")
    print(f"Test searches:  {len(te_g):,}")
    print(f"Test group size quantiles:  min={te_g['n'].min()}, p25={te_g['n'].quantile(0.25)}, med={te_g['n'].median()}, p75={te_g['n'].quantile(0.75)}, p95={te_g['n'].quantile(0.95)}, max={te_g['n'].max()}")

    print(f"\n=== TRAIN / TEST OVERLAP ===")
    for col in ["search_id", "item_id", "query", "category", "location_id"]:
        if col in train.columns and col in test.columns:
            tr_set = set(train[col].drop_nulls().unique().to_list())
            te_vals = test[col].drop_nulls()
            te_set = set(te_vals.unique().to_list())
            overlap_uniq = len(tr_set & te_set) / max(len(te_set), 1) * 100
            overlap_rows = te_vals.is_in(list(tr_set)).mean() * 100
            print(f"  {col:15s}: train_uniq={len(tr_set):9,}, test_uniq={len(te_set):9,}, uniq_overlap={overlap_uniq:5.2f}%, test_row_overlap={overlap_rows:5.2f}%")

    print(f"\n=== PCTR BASELINE NDCG@10 ===")
    ndcg_pctr = compute_ndcg_at_k(
        train["search_id"].to_numpy(),
        train["item_id"].to_numpy(),
        train["target"].to_numpy(),
        train["pctr"].fill_null(-1e9).to_numpy(),
    )
    print(f"Full train pctr-only NDCG@10: {ndcg_pctr:.6f}")

    # Last 2 days of train
    max_day = int(train["day"].max())
    val = train.filter(pl.col("day") >= max_day - 1)
    ndcg_val_pctr = compute_ndcg_at_k(
        val["search_id"].to_numpy(),
        val["item_id"].to_numpy(),
        val["target"].to_numpy(),
        val["pctr"].fill_null(-1e9).to_numpy(),
    )
    print(f"Last 2 days (day >= {max_day - 1}) pctr-only NDCG@10: {ndcg_val_pctr:.6f}")

    print(f"\n=== SAMPLE ROWS ===")
    print(train.head(5))


if __name__ == "__main__":
    main()
