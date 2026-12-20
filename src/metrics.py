"""Exact NDCG@10 metric matching Avito DS Bootcamp specification."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_ndcg_at_k(
    search_ids: np.ndarray,
    item_ids: np.ndarray,
    targets: np.ndarray,
    scores: np.ndarray,
    k: int = 10,
) -> float:
    """Compute mean NDCG@k over queries with at least one positive target.

    Tie-breaking: higher score first; on equal scores, lexicographically smaller item_id first.
    Discount: target / log2(i + 1) for 1-indexed position i = 1..k.
    """
    df = pd.DataFrame(
        {
            "search_id": search_ids,
            "item_id": item_ids,
            "target": np.asarray(targets, dtype=np.float64),
            "score": np.asarray(scores, dtype=np.float64),
        }
    )

    # Filter to queries with at least one positive target
    q_max = df.groupby("search_id", sort=False)["target"].transform("max")
    df = df.loc[q_max > 0].copy()
    if df.empty:
        return 0.0

    # Discounts for positions 0..k-1 (1-indexed: 1..k)
    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))

    # Predicted ranking: search_id asc, score desc, item_id asc
    df_pred = df.sort_values(
        ["search_id", "score", "item_id"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    pos_pred = df_pred.groupby("search_id", sort=False).cumcount().to_numpy()
    mask_pred = pos_pred < k
    dcg = (
        pd.Series(
            df_pred["target"].to_numpy()[mask_pred] * discounts[pos_pred[mask_pred]],
            index=df_pred["search_id"].to_numpy()[mask_pred],
        )
        .groupby(level=0, sort=False)
        .sum()
    )

    # Ideal ranking: search_id asc, target desc
    df_ideal = df.sort_values(
        ["search_id", "target"],
        ascending=[True, False],
        kind="mergesort",
    )
    pos_ideal = df_ideal.groupby("search_id", sort=False).cumcount().to_numpy()
    mask_ideal = pos_ideal < k
    idcg = (
        pd.Series(
            df_ideal["target"].to_numpy()[mask_ideal] * discounts[pos_ideal[mask_ideal]],
            index=df_ideal["search_id"].to_numpy()[mask_ideal],
        )
        .groupby(level=0, sort=False)
        .sum()
    )

    ndcg = (dcg / idcg.reindex(dcg.index)).to_numpy()
    return float(np.mean(ndcg))


def compute_ndcg_fast(
    group_lengths: np.ndarray,
    targets: np.ndarray,
    scores: np.ndarray,
    item_ids: np.ndarray | None = None,
    k: int = 10,
) -> float:
    """Fast NDCG@k when rows are already contiguous by search_id."""
    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))
    ndcgs = []
    offset = 0
    for length in group_lengths:
        end = offset + length
        t = targets[offset:end]
        if t.max() > 0:
            s = scores[offset:end]
            if item_ids is not None:
                ids = item_ids[offset:end]
                order = np.lexsort((ids, -s))
            else:
                order = np.argsort(-s, kind="mergesort")
            top = min(k, length)
            dcg = float(np.dot(t[order[:top]], discounts[:top]))
            ideal_t = np.sort(t)[::-1][:top]
            idcg = float(np.dot(ideal_t, discounts[:top]))
            ndcgs.append(dcg / idcg)
        offset = end
    return float(np.mean(ndcgs)) if ndcgs else 0.0
