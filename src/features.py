"""Feature engineering pipeline for Avito Search Ad Ranking (NDCG@10)."""

from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np
import polars as pl

from src.text_features import add_text_features

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"


def _add_base_and_group_features(df: pl.DataFrame, is_test: bool) -> pl.DataFrame:
    """Add base transformed features, adjusted user-history features, and within-search group features."""
    eps = 1e-6

    # Cast numeric columns defensively in case of high-null columns
    uih_col = pl.col("user_item_hours_since_view").cast(pl.Float64, strict=False)
    ulh_col = pl.col("user_logcat_hours_since_view").cast(pl.Float64, strict=False)
    if is_test:
        shift_expr = (pl.col("day").cast(pl.Float64) - 8.0) * 24.0
        uih_adj = (uih_col - shift_expr).clip(lower_bound=0.0)
        ulh_adj = (ulh_col - shift_expr).clip(lower_bound=0.0)
    else:
        uih_adj = uih_col.clip(lower_bound=0.0)
        ulh_adj = ulh_col.clip(lower_bound=0.0)

    df = df.with_columns(
        pl.col("pctr").cast(pl.Float32).alias("pctr"),
        (
            (pl.col("pctr").cast(pl.Float64).clip(eps, 1.0 - eps) / (1.0 - pl.col("pctr").cast(pl.Float64).clip(eps, 1.0 - eps))).log()
        ).cast(pl.Float32).alias("logit_pctr"),
        (pl.col("pctr").cast(pl.Float64) + eps).log().cast(pl.Float32).alias("log_pctr"),
        pl.col("price").cast(pl.Float64).clip(lower_bound=0.0).log1p().cast(pl.Float32).alias("log_price"),
        (pl.col("price") == 0).cast(pl.Float32).alias("price_is_zero"),
        (pl.col("price") == 1).cast(pl.Float32).alias("price_is_one"),
        ((pl.col("price") > 0) & ((pl.col("price") % 100) == 0)).cast(pl.Float32).alias("price_mod_100"),
        ((pl.col("price") > 0) & ((pl.col("price") % 1000) == 0)).cast(pl.Float32).alias("price_mod_1000"),
        pl.col("item_age_days").cast(pl.Float32).alias("item_age_days"),
        pl.col("item_age_days").cast(pl.Float64).clip(lower_bound=0.0).log1p().cast(pl.Float32).alias("log_age"),
        (pl.col("item_age_days") <= 1.0).cast(pl.Float32).alias("is_fresh_1d"),
        (pl.col("item_age_days") <= 3.0).cast(pl.Float32).alias("is_fresh_3d"),
        (pl.col("item_age_days") <= 7.0).cast(pl.Float32).alias("is_fresh_7d"),
        pl.col("user_known").cast(pl.Float64, strict=False).fill_null(0.0).cast(pl.Float32).alias("user_known"),
        pl.col("user_history_present").cast(pl.Float64, strict=False).fill_null(0.0).cast(pl.Float32).alias("user_history_present"),
        pl.col("user_views_7d").cast(pl.Float64, strict=False).fill_null(0.0).clip(lower_bound=0.0).log1p().cast(pl.Float32).alias("log_user_views_7d"),
        pl.col("user_item_views_7d").cast(pl.Float64, strict=False).fill_null(0.0).cast(pl.Float32).alias("user_item_views_7d"),
        (pl.col("user_item_views_7d").cast(pl.Float64, strict=False).fill_null(0.0) > 0).cast(pl.Float32).alias("has_seen_item"),
        pl.col("user_item_views_7d").cast(pl.Float64, strict=False).fill_null(0.0).clip(lower_bound=0.0).log1p().cast(pl.Float32).alias("log_user_item_views_7d"),
        pl.col("user_logcat_views_7d").cast(pl.Float64, strict=False).fill_null(0.0).clip(lower_bound=0.0).log1p().cast(pl.Float32).alias("log_user_logcat_views_7d"),
        pl.col("user_logcat_view_share_7d").cast(pl.Float32, strict=False).alias("user_logcat_view_share_7d"),
        uih_adj.cast(pl.Float32).alias("user_item_hours_adj"),
        uih_adj.log1p().cast(pl.Float32).alias("log_user_item_hours_adj"),
        ulh_adj.cast(pl.Float32).alias("user_logcat_hours_adj"),
        ulh_adj.log1p().cast(pl.Float32).alias("log_user_logcat_hours_adj"),
        pl.col("user_logcat_median_view_price_7d").cast(pl.Float64, strict=False).clip(lower_bound=0.0).log1p().cast(pl.Float32).alias("log_user_logcat_med_price"),
        pl.col("price_vs_user_logcat_median_7d").cast(pl.Float32, strict=False).alias("price_vs_user_logcat_median_7d"),
        pl.col("price_vs_user_logcat_median_7d").cast(pl.Float32, strict=False).abs().cast(pl.Float32).alias("abs_price_vs_user_med"),
        (pl.col("price_vs_user_logcat_median_7d").cast(pl.Float32, strict=False) < 0).cast(pl.Float32).alias("price_below_user_med"),
    )

    # Interactions between pctr, user history, age, and text relevance
    df = df.with_columns(
        (pl.col("pctr") * pl.col("has_seen_item")).cast(pl.Float32).alias("pctr_x_seen_item"),
        (pl.col("pctr") * pl.col("log_user_item_views_7d")).cast(pl.Float32).alias("pctr_x_log_uiv"),
        (pl.col("pctr") * pl.col("user_logcat_view_share_7d").fill_null(0.0)).cast(pl.Float32).alias("pctr_x_logcat_share"),
        (pl.col("pctr") / (pl.col("log_age") + 1.0)).cast(pl.Float32).alias("pctr_div_log_age"),
        (pl.col("pctr") * pl.col("txt_stem4_q_cov")).cast(pl.Float32).alias("pctr_x_stem4_cov"),
        (pl.col("pctr") * pl.col("txt_char_tfidf_cos")).cast(pl.Float32).alias("pctr_x_char_cos"),
        (pl.col("pctr") * pl.col("txt_word_tfidf_cos")).cast(pl.Float32).alias("pctr_x_word_cos"),
        (pl.col("user_item_views_7d") / (pl.col("user_views_7d").fill_null(0).cast(pl.Float32) + 1.0)).cast(pl.Float32).alias("user_item_view_share"),
        (pl.col("user_item_views_7d") / (pl.col("user_logcat_views_7d").fill_null(0).cast(pl.Float32) + 1.0)).cast(pl.Float32).alias("user_item_logcat_share"),
    )

    # Within-search (listwise) ranking features
    g = "search_id"
    df = df.with_columns(
        pl.len().over(g).cast(pl.Float32).alias("search_size"),
        # pctr group stats
        pl.col("pctr").max().over(g).alias("_s_pctr_max"),
        pl.col("pctr").mean().over(g).alias("_s_pctr_mean"),
        pl.col("pctr").std().over(g).fill_null(0.0).alias("_s_pctr_std"),
        pl.col("pctr").median().over(g).alias("_s_pctr_med"),
        pl.col("pctr").sum().over(g).alias("_s_pctr_sum"),
        pl.col("pctr").rank(method="average", descending=True).over(g).cast(pl.Float32).alias("pctr_rank_desc"),
        # logit_pctr group stats
        pl.col("logit_pctr").max().over(g).alias("_s_lpctr_max"),
        pl.col("logit_pctr").mean().over(g).alias("_s_lpctr_mean"),
        pl.col("logit_pctr").std().over(g).fill_null(0.0).alias("_s_lpctr_std"),
        # price group stats
        pl.col("log_price").median().over(g).alias("_s_lprice_med"),
        pl.col("log_price").mean().over(g).alias("_s_lprice_mean"),
        pl.col("log_price").std().over(g).fill_null(0.0).alias("_s_lprice_std"),
        pl.col("log_price").min().over(g).alias("_s_lprice_min"),
        pl.col("price").rank(method="average", descending=False).over(g).cast(pl.Float32).alias("price_rank_asc"),
        # age group stats
        pl.col("log_age").median().over(g).alias("_s_lage_med"),
        pl.col("log_age").mean().over(g).alias("_s_lage_mean"),
        pl.col("log_age").std().over(g).fill_null(0.0).alias("_s_lage_std"),
        pl.col("item_age_days").rank(method="average", descending=False).over(g).cast(pl.Float32).alias("age_rank_asc"),
        # text group stats
        pl.col("txt_char_tfidf_cos").max().over(g).alias("_s_char_max"),
        pl.col("txt_char_tfidf_cos").mean().over(g).alias("_s_char_mean"),
        pl.col("txt_char_tfidf_cos").std().over(g).fill_null(0.0).alias("_s_char_std"),
        pl.col("txt_char_tfidf_cos").rank(method="average", descending=True).over(g).cast(pl.Float32).alias("char_cos_rank_desc"),
        pl.col("txt_word_tfidf_cos").max().over(g).alias("_s_word_max"),
        pl.col("txt_word_tfidf_cos").mean().over(g).alias("_s_word_mean"),
        pl.col("txt_word_tfidf_cos").std().over(g).fill_null(0.0).alias("_s_word_std"),
        pl.col("txt_word_tfidf_cos").rank(method="average", descending=True).over(g).cast(pl.Float32).alias("word_cos_rank_desc"),
        pl.col("txt_stem4_q_cov").max().over(g).alias("_s_stem4_max"),
        pl.col("txt_stem4_q_cov").mean().over(g).alias("_s_stem4_mean"),
        pl.col("txt_stem4_q_cov").std().over(g).fill_null(0.0).alias("_s_stem4_std"),
        pl.col("txt_stem4_q_cov").rank(method="average", descending=True).over(g).cast(pl.Float32).alias("stem4_cov_rank_desc"),
        pl.col("txt_tok_jaccard").mean().over(g).alias("_s_jac_mean"),
        pl.col("txt_tok_jaccard").std().over(g).fill_null(0.0).alias("_s_jac_std"),
        pl.col("txt_dig_mismatch").mean().over(g).alias("_s_digmis_mean"),
        pl.col("txt_t_len").mean().over(g).alias("_s_tlen_mean"),
        # pctr*text interaction group stats
        pl.col("pctr_x_char_cos").max().over(g).alias("_s_pxc_max"),
        pl.col("pctr_x_char_cos").mean().over(g).alias("_s_pxc_mean"),
        pl.col("pctr_x_char_cos").std().over(g).fill_null(0.0).alias("_s_pxc_std"),
        pl.col("pctr_x_stem4_cov").max().over(g).alias("_s_pxs_max"),
        pl.col("pctr_x_stem4_cov").mean().over(g).alias("_s_pxs_mean"),
        pl.col("pctr_x_stem4_cov").std().over(g).fill_null(0.0).alias("_s_pxs_std"),
        # pctr quantile / cutoff anchors within search
        pl.col("pctr").quantile(0.9, interpolation="linear").over(g).alias("_s_pctr_q90"),
        pl.col("pctr").quantile(0.75, interpolation="linear").over(g).alias("_s_pctr_q75"),
        pl.col("log_age").min().over(g).alias("_s_lage_min"),
        # user item/logcat within-search stats
        pl.col("user_item_views_7d").max().over(g).alias("_s_uiv_max"),
        pl.col("has_seen_item").max().over(g).alias("search_has_seen_item"),
        pl.col("has_seen_item").mean().over(g).cast(pl.Float32).alias("search_seen_item_rate"),
        pl.col("log_user_logcat_views_7d").max().over(g).alias("_s_ulv_max"),
        pl.col("user_logcat_view_share_7d").max().over(g).alias("_s_ulvs_max"),
        pl.col("abs_price_vs_user_med").min().over(g).alias("_s_apvu_min"),
        pl.col("abs_price_vs_user_med").mean().over(g).alias("_s_apvu_mean"),
        pl.col("abs_price_vs_user_med").rank(method="average", descending=False).over(g).cast(pl.Float32).alias("abs_price_vs_user_rank_asc"),
        pl.col("price_vs_user_logcat_median_7d").mean().over(g).alias("_s_pvu_mean"),
        # duplicate price / title count in search (detects mass commercial postings)
        pl.len().over([g, "price"]).cast(pl.Float32).alias("same_price_cnt_in_search"),
        pl.len().over([g, "title"]).cast(pl.Float32).alias("same_title_cnt_in_search"),
    )

    df = df.with_columns(
        (pl.col("pctr_rank_desc") / pl.col("search_size")).cast(pl.Float32).alias("pctr_pct_rank"),
        (pl.col("pctr") - pl.col("_s_pctr_max")).cast(pl.Float32).alias("pctr_diff_max"),
        (pl.col("pctr") / (pl.col("_s_pctr_max") + eps)).cast(pl.Float32).alias("pctr_ratio_max"),
        (pl.col("pctr") - pl.col("_s_pctr_mean")).cast(pl.Float32).alias("pctr_diff_mean"),
        ((pl.col("pctr") - pl.col("_s_pctr_mean")) / (pl.col("_s_pctr_std") + eps)).cast(pl.Float32).alias("pctr_zscore"),
        (pl.col("pctr") - pl.col("_s_pctr_med")).cast(pl.Float32).alias("pctr_diff_med"),
        (pl.col("pctr") / (pl.col("_s_pctr_sum") + eps)).cast(pl.Float32).alias("pctr_share"),
        pl.col("_s_pctr_max").cast(pl.Float32).alias("search_pctr_max"),
        pl.col("_s_pctr_mean").cast(pl.Float32).alias("search_pctr_mean"),
        pl.col("_s_pctr_std").cast(pl.Float32).alias("search_pctr_std"),
        (pl.col("logit_pctr") - pl.col("_s_lpctr_max")).cast(pl.Float32).alias("logit_pctr_diff_max"),
        (pl.col("logit_pctr") - pl.col("_s_lpctr_mean")).cast(pl.Float32).alias("logit_pctr_diff_mean"),
        ((pl.col("logit_pctr") - pl.col("_s_lpctr_mean")) / (pl.col("_s_lpctr_std") + eps)).cast(pl.Float32).alias("logit_pctr_zscore"),
        (pl.col("price_rank_asc") / pl.col("search_size")).cast(pl.Float32).alias("price_pct_rank"),
        (pl.col("log_price") - pl.col("_s_lprice_med")).cast(pl.Float32).alias("log_price_diff_med"),
        (pl.col("log_price") - pl.col("_s_lprice_med")).abs().cast(pl.Float32).alias("abs_log_price_diff_med"),
        (pl.col("log_price") - pl.col("_s_lprice_mean")).cast(pl.Float32).alias("log_price_diff_mean"),
        ((pl.col("log_price") - pl.col("_s_lprice_mean")) / (pl.col("_s_lprice_std") + eps)).cast(pl.Float32).alias("log_price_zscore"),
        (pl.col("log_price") - pl.col("_s_lprice_min")).cast(pl.Float32).alias("log_price_diff_min"),
        (pl.col("age_rank_asc") / pl.col("search_size")).cast(pl.Float32).alias("age_pct_rank"),
        (pl.col("log_age") - pl.col("_s_lage_med")).cast(pl.Float32).alias("log_age_diff_med"),
        (pl.col("log_age") - pl.col("_s_lage_mean")).cast(pl.Float32).alias("log_age_diff_mean"),
        ((pl.col("log_age") - pl.col("_s_lage_mean")) / (pl.col("_s_lage_std") + eps)).cast(pl.Float32).alias("log_age_zscore"),
        (pl.col("char_cos_rank_desc") / pl.col("search_size")).cast(pl.Float32).alias("char_cos_pct_rank"),
        (pl.col("txt_char_tfidf_cos") - pl.col("_s_char_max")).cast(pl.Float32).alias("char_cos_diff_max"),
        (pl.col("txt_char_tfidf_cos") - pl.col("_s_char_mean")).cast(pl.Float32).alias("char_cos_diff_mean"),
        ((pl.col("txt_char_tfidf_cos") - pl.col("_s_char_mean")) / (pl.col("_s_char_std") + eps)).cast(pl.Float32).alias("char_cos_zscore"),
        (pl.col("txt_word_tfidf_cos") - pl.col("_s_word_max")).cast(pl.Float32).alias("word_cos_diff_max"),
        (pl.col("txt_word_tfidf_cos") - pl.col("_s_word_mean")).cast(pl.Float32).alias("word_cos_diff_mean"),
        ((pl.col("txt_word_tfidf_cos") - pl.col("_s_word_mean")) / (pl.col("_s_word_std") + eps)).cast(pl.Float32).alias("word_cos_zscore"),
        (pl.col("word_cos_rank_desc") / pl.col("search_size")).cast(pl.Float32).alias("word_cos_pct_rank"),
        (pl.col("txt_stem4_q_cov") - pl.col("_s_stem4_max")).cast(pl.Float32).alias("stem4_cov_diff_max"),
        (pl.col("txt_stem4_q_cov") - pl.col("_s_stem4_mean")).cast(pl.Float32).alias("stem4_cov_diff_mean"),
        ((pl.col("txt_stem4_q_cov") - pl.col("_s_stem4_mean")) / (pl.col("_s_stem4_std") + eps)).cast(pl.Float32).alias("stem4_cov_zscore"),
        (pl.col("stem4_cov_rank_desc") / pl.col("search_size")).cast(pl.Float32).alias("stem4_cov_pct_rank"),
        ((pl.col("txt_tok_jaccard") - pl.col("_s_jac_mean")) / (pl.col("_s_jac_std") + eps)).cast(pl.Float32).alias("tok_jac_zscore"),
        (pl.col("txt_dig_mismatch") - pl.col("_s_digmis_mean")).cast(pl.Float32).alias("dig_mismatch_diff_mean"),
        (pl.col("txt_t_len") - pl.col("_s_tlen_mean")).cast(pl.Float32).alias("t_len_diff_mean"),
        (pl.col("pctr_x_char_cos") - pl.col("_s_pxc_max")).cast(pl.Float32).alias("pxc_diff_max"),
        ((pl.col("pctr_x_char_cos") - pl.col("_s_pxc_mean")) / (pl.col("_s_pxc_std") + eps)).cast(pl.Float32).alias("pxc_zscore"),
        (pl.col("pctr_x_stem4_cov") - pl.col("_s_pxs_max")).cast(pl.Float32).alias("pxs_diff_max"),
        ((pl.col("pctr_x_stem4_cov") - pl.col("_s_pxs_mean")) / (pl.col("_s_pxs_std") + eps)).cast(pl.Float32).alias("pxs_zscore"),
        (pl.col("pctr") - pl.col("_s_pctr_q90")).cast(pl.Float32).alias("pctr_diff_q90"),
        (pl.col("pctr") - pl.col("_s_pctr_q75")).cast(pl.Float32).alias("pctr_diff_q75"),
        (pl.col("log_age") - pl.col("_s_lage_min")).cast(pl.Float32).alias("log_age_diff_min"),
        (pl.col("user_item_views_7d") - pl.col("_s_uiv_max")).cast(pl.Float32).alias("uiv_diff_max"),
        (pl.col("log_user_logcat_views_7d") - pl.col("_s_ulv_max")).cast(pl.Float32).alias("ulv_diff_max"),
        (pl.col("user_logcat_view_share_7d") - pl.col("_s_ulvs_max")).cast(pl.Float32).alias("ulvs_diff_max"),
        (pl.col("abs_price_vs_user_med") - pl.col("_s_apvu_min")).cast(pl.Float32).alias("abs_price_vs_user_diff_min"),
        (pl.col("abs_price_vs_user_med") - pl.col("_s_apvu_mean")).cast(pl.Float32).alias("abs_price_vs_user_diff_mean"),
        (pl.col("abs_price_vs_user_rank_asc") / pl.col("search_size")).cast(pl.Float32).alias("abs_price_vs_user_pct_rank"),
        (pl.col("price_vs_user_logcat_median_7d") - pl.col("_s_pvu_mean")).cast(pl.Float32).alias("price_vs_user_diff_mean"),
        (pl.col("same_price_cnt_in_search") / pl.col("search_size")).cast(pl.Float32).alias("same_price_share_in_search"),
        (pl.col("same_title_cnt_in_search") / pl.col("search_size")).cast(pl.Float32).alias("same_title_share_in_search"),
    ).drop([c for c in df.columns if c.startswith("_s_")])

    return df


def _add_global_nontarget_aggs(train: pl.DataFrame, test: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Scale-invariant context aggregations fit on train (and joined to both train & test)."""
    # Category stats
    cat_agg = train.group_by("category").agg(
        pl.col("pctr").mean().cast(pl.Float32).alias("cat_mean_pctr"),
        pl.col("log_price").median().cast(pl.Float32).alias("cat_med_log_price"),
        pl.col("log_age").mean().cast(pl.Float32).alias("cat_mean_log_age"),
    )
    # Location stats
    loc_agg = train.group_by("location_id").agg(
        pl.col("pctr").mean().cast(pl.Float32).alias("loc_mean_pctr"),
    )
    # Query stats
    q_agg = train.group_by("query").agg(
        pl.col("pctr").mean().cast(pl.Float32).alias("q_mean_pctr"),
        pl.col("log_price").median().cast(pl.Float32).alias("q_med_log_price"),
        pl.len().log1p().cast(pl.Float32).alias("q_log_freq"),
    )
    # Item stats (from combined train+test non-target pctr/price/age for stable item baseline)
    both_item = pl.concat([
        train.select(["item_id", "pctr", "log_price"]),
        test.select(["item_id", "pctr", "log_price"]),
    ])
    item_agg = both_item.group_by("item_id").agg(
        pl.col("pctr").mean().cast(pl.Float32).alias("item_mean_pctr"),
        pl.col("pctr").std().fill_null(0.0).cast(pl.Float32).alias("item_std_pctr"),
    )

    def _join(df: pl.DataFrame) -> pl.DataFrame:
        return (
            df.join(cat_agg, on="category", how="left")
            .join(loc_agg, on="location_id", how="left")
            .join(q_agg, on="query", how="left")
            .join(item_agg, on="item_id", how="left")
            .with_columns(
                (pl.col("pctr") - pl.col("cat_mean_pctr")).cast(pl.Float32).alias("pctr_diff_cat"),
                (pl.col("pctr") / (pl.col("cat_mean_pctr") + 1e-6)).cast(pl.Float32).alias("pctr_ratio_cat"),
                (pl.col("log_price") - pl.col("cat_med_log_price")).cast(pl.Float32).alias("log_price_diff_cat"),
                (pl.col("log_age") - pl.col("cat_mean_log_age")).cast(pl.Float32).alias("log_age_diff_cat"),
                (pl.col("pctr") - pl.col("loc_mean_pctr")).cast(pl.Float32).alias("pctr_diff_loc"),
                (pl.col("pctr") - pl.col("q_mean_pctr")).cast(pl.Float32).alias("pctr_diff_q"),
                (pl.col("log_price") - pl.col("q_med_log_price")).cast(pl.Float32).alias("log_price_diff_q"),
                (pl.col("pctr") - pl.col("item_mean_pctr")).cast(pl.Float32).alias("pctr_diff_item"),
            )
        )

    return _join(train), _join(test)


def add_oof_target_encoding(
    train: pl.DataFrame,
    test: pl.DataFrame,
    fit_days: list[int] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Leakage-free leave-one-day-out target encoding for train, and full-fit-days TE for test.

    If `fit_days` is provided (e.g. [0, 1, 2] for temporal holdout), test (and val days not in fit_days)
    only see statistics from `fit_days`, while rows inside `fit_days` use leave-one-day-out within `fit_days`.
    """
    all_days = sorted(train["day"].unique().to_list())
    if fit_days is None:
        fit_days = all_days

    fit_df = train.filter(pl.col("day").is_in(fit_days))
    global_click = float((fit_df["target"] >= 1).mean())
    global_contact = float((fit_df["target"] == 3).mean())
    global_target = float(fit_df["target"].mean())
    global_pctr = float(fit_df["pctr"].mean())
    global_ratio = global_target / max(global_pctr, 1e-6)

    def _compute_te_tables(src: pl.DataFrame) -> dict[str, pl.DataFrame]:
        cat_te = src.group_by("category").agg(
            pl.len().alias("cnt"),
            (pl.col("target") >= 1).sum().alias("s_clk"),
            (pl.col("target") == 3).sum().alias("s_con"),
            pl.col("target").sum().alias("s_tgt"),
            pl.col("pctr").sum().alias("s_pctr"),
        ).with_columns(
            ((pl.col("s_clk") + 50.0 * global_click) / (pl.col("cnt") + 50.0)).cast(pl.Float32).alias("te_cat_click"),
            ((pl.col("s_con") + 50.0 * global_contact) / (pl.col("cnt") + 50.0)).cast(pl.Float32).alias("te_cat_contact"),
            ((pl.col("s_tgt") + 50.0 * global_target) / (pl.col("cnt") + 50.0)).cast(pl.Float32).alias("te_cat_target"),
            ((pl.col("s_tgt") + 50.0 * global_target) / (pl.col("s_pctr") + 50.0 * global_pctr)).cast(pl.Float32).alias("te_cat_tgt_over_pctr"),
            ((pl.col("s_con") + 10.0 * (global_contact / max(global_click, 1e-6))) / (pl.col("s_clk") + 10.0)).cast(pl.Float32).alias("te_cat_con_given_clk"),
        ).select(["category", "te_cat_click", "te_cat_contact", "te_cat_target", "te_cat_tgt_over_pctr", "te_cat_con_given_clk"])

        loc_te = src.group_by("location_id").agg(
            pl.len().alias("cnt"),
            pl.col("target").sum().alias("s_tgt"),
            pl.col("pctr").sum().alias("s_pctr"),
        ).with_columns(
            ((pl.col("s_tgt") + 50.0 * global_target) / (pl.col("cnt") + 50.0)).cast(pl.Float32).alias("te_loc_target"),
            ((pl.col("s_tgt") + 50.0 * global_target) / (pl.col("s_pctr") + 50.0 * global_pctr)).cast(pl.Float32).alias("te_loc_tgt_over_pctr"),
        ).select(["location_id", "te_loc_target", "te_loc_tgt_over_pctr"])

        q_te = src.group_by("query").agg(
            pl.len().alias("cnt"),
            pl.col("target").sum().alias("s_tgt"),
            (pl.col("target") == 3).sum().alias("s_con"),
        ).with_columns(
            ((pl.col("s_tgt") + 30.0 * global_target) / (pl.col("cnt") + 30.0)).cast(pl.Float32).alias("te_q_target"),
            ((pl.col("s_con") + 30.0 * global_contact) / (pl.col("cnt") + 30.0)).cast(pl.Float32).alias("te_q_contact"),
        ).select(["query", "te_q_target", "te_q_contact"])

        item_te = src.group_by("item_id").agg(
            pl.len().alias("cnt"),
            pl.col("target").sum().alias("s_tgt"),
            (pl.col("target") >= 1).sum().alias("s_clk"),
            (pl.col("target") == 3).sum().alias("s_con"),
            pl.col("pctr").sum().alias("s_pctr"),
        ).with_columns(
            ((pl.col("s_tgt") + 15.0 * global_target) / (pl.col("cnt") + 15.0)).cast(pl.Float32).alias("te_item_target"),
            ((pl.col("s_clk") + 15.0 * global_click) / (pl.col("cnt") + 15.0)).cast(pl.Float32).alias("te_item_click"),
            ((pl.col("s_con") + 15.0 * global_contact) / (pl.col("cnt") + 15.0)).cast(pl.Float32).alias("te_item_contact"),
            ((pl.col("s_tgt") - pl.col("s_pctr") * global_ratio) / (pl.col("cnt") + 15.0)).cast(pl.Float32).alias("te_item_resid"),
            pl.col("cnt").log1p().cast(pl.Float32).alias("te_item_hist_log_cnt"),
        ).select(["item_id", "te_item_target", "te_item_click", "te_item_contact", "te_item_resid", "te_item_hist_log_cnt"])

        return {"cat": cat_te, "loc": loc_te, "q": q_te, "item": item_te}

    def _apply_te(df: pl.DataFrame, tables: dict[str, pl.DataFrame]) -> pl.DataFrame:
        out = (
            df.join(tables["cat"], on="category", how="left")
            .join(tables["loc"], on="location_id", how="left")
            .join(tables["q"], on="query", how="left")
            .join(tables["item"], on="item_id", how="left")
            .with_columns(
                pl.col("te_cat_click").fill_null(global_click),
                pl.col("te_cat_contact").fill_null(global_contact),
                pl.col("te_cat_target").fill_null(global_target),
                pl.col("te_cat_tgt_over_pctr").fill_null(global_ratio),
                pl.col("te_cat_con_given_clk").fill_null(global_contact / max(global_click, 1e-6)),
                pl.col("te_loc_target").fill_null(global_target),
                pl.col("te_loc_tgt_over_pctr").fill_null(global_ratio),
                pl.col("te_q_target").fill_null(global_target),
                pl.col("te_q_contact").fill_null(global_contact),
                pl.col("te_item_target").fill_null(global_target),
                pl.col("te_item_click").fill_null(global_click),
                pl.col("te_item_contact").fill_null(global_contact),
                pl.col("te_item_resid").fill_null(0.0),
                pl.col("te_item_hist_log_cnt").fill_null(0.0),
            )
            .with_columns(
                (pl.col("pctr") * pl.col("te_cat_tgt_over_pctr")).cast(pl.Float32).alias("pctr_calibrated_cat"),
                (pl.col("te_item_target") - pl.col("te_item_target").mean().over("search_id")).cast(pl.Float32).alias("te_item_diff_search"),
                (pl.col("te_item_resid") - pl.col("te_item_resid").mean().over("search_id")).cast(pl.Float32).alias("te_item_resid_diff_search"),
            )
        )
        return out

    # Full fit_days tables for val days (outside fit_days) and test
    full_tables = _compute_te_tables(fit_df)

    # Apply day-by-day to train (leave-one-day-out inside fit_days; full_tables for val days)
    parts = []
    for d in all_days:
        sub = train.filter(pl.col("day") == d)
        if d in fit_days:
            src = fit_df.filter(pl.col("day") != d)
            tables = _compute_te_tables(src)
            parts.append(_apply_te(sub, tables))
        else:
            parts.append(_apply_te(sub, full_tables))
    train_out = pl.concat(parts, how="vertical").sort(["day", "search_id", "item_id"])
    test_out = _apply_te(test, full_tables).sort(["search_id", "item_id"])
    return train_out, test_out


def build_base_features(force: bool = False) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build and cache base + text + group + global non-target features (no target encoding yet)."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    tr_path = ARTIFACTS_DIR / "base_train.parquet"
    te_path = ARTIFACTS_DIR / "base_test.parquet"

    if not force and tr_path.exists() and te_path.exists():
        print("Loading cached base features from parquet...", flush=True)
        return pl.read_parquet(tr_path), pl.read_parquet(te_path)

    t0 = time.time()
    print("Reading train.csv.gz and test.csv.gz...", flush=True)
    train = pl.read_csv(DATA_DIR / "train.csv.gz", infer_schema_length=100000)
    test = pl.read_csv(DATA_DIR / "test.csv.gz", infer_schema_length=100000)

    n_train = len(train)
    txt_tr_path = ARTIFACTS_DIR / "text_train.parquet"
    txt_te_path = ARTIFACTS_DIR / "text_test.parquet"
    if txt_tr_path.exists() and txt_te_path.exists():
        print("Loading cached text features...", flush=True)
        txt_tr = pl.read_parquet(txt_tr_path)
        txt_te = pl.read_parquet(txt_te_path)
    else:
        print(f"Computing text features on {n_train + len(test):,} rows...", flush=True)
        combined_txt = pl.concat([
            train.select(["query", "title"]),
            test.select(["query", "title"]),
        ])
        fit_mask = np.zeros(len(combined_txt), dtype=bool)
        fit_mask[:n_train] = True
        combined_txt = add_text_features(combined_txt, fit_mask=fit_mask)
        txt_cols = [c for c in combined_txt.columns if c not in ("query", "title")]
        txt_tr = combined_txt.slice(0, n_train).select(txt_cols)
        txt_te = combined_txt.slice(n_train, len(test)).select(txt_cols)
        txt_tr.write_parquet(txt_tr_path)
        txt_te.write_parquet(txt_te_path)
        del combined_txt
        gc.collect()
        print(f"Text features done & cached in {time.time() - t0:.1f}s ({len(txt_cols)} features).", flush=True)

    train = pl.concat([train, txt_tr], how="horizontal")
    test = pl.concat([test, txt_te], how="horizontal")
    del txt_tr, txt_te
    gc.collect()

    print("Computing base & within-search group features...", flush=True)
    train = _add_base_and_group_features(train, is_test=False)
    test = _add_base_and_group_features(test, is_test=True)

    print("Computing global non-target aggregations...", flush=True)
    train, test = _add_global_nontarget_aggs(train, test)

    # Sort by search_id, item_id so groups are contiguous for rankers
    train = train.sort(["day", "search_id", "item_id"])
    test = test.sort(["search_id", "item_id"])

    # Drop raw title to save RAM/disk (keep query for TE, then drop before modeling)
    train = train.drop(["title"])
    test = test.drop(["title"])

    print(f"Saving cached base features ({train.shape}, {test.shape})...", flush=True)
    train.write_parquet(tr_path)
    test.write_parquet(te_path)
    print(f"Base feature engineering finished in {time.time() - t0:.1f}s.", flush=True)
    return train, test


NON_FEATURE_COLS = {
    "search_id",
    "item_id",
    "day",
    "query",
    "title",
    "target",
    "location_id",
    "user_item_hours_since_view",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "user_views_7d",
    "user_logcat_views_7d",
}


def get_feature_columns(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NON_FEATURE_COLS]
