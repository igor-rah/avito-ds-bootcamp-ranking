"""Fast query-title text relevance features (lexical + IDF word/char cosine)."""

from __future__ import annotations

import re
import numpy as np
import polars as pl
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

TOKEN_RE = re.compile(r"[а-яёa-z0-9]+")
DIGIT_RE = re.compile(r"\d+")
LATIN_RE = re.compile(r"[a-z]+")


def _compute_lexical_for_unique_pairs(queries: list[str], titles: list[str]) -> dict[str, np.ndarray]:
    n = len(queries)
    exact_match = np.zeros(n, dtype=np.float32)
    q_in_t = np.zeros(n, dtype=np.float32)
    t_in_q = np.zeros(n, dtype=np.float32)
    t_starts_q = np.zeros(n, dtype=np.float32)
    tok_overlap = np.zeros(n, dtype=np.float32)
    tok_q_cov = np.zeros(n, dtype=np.float32)
    tok_t_prec = np.zeros(n, dtype=np.float32)
    tok_jaccard = np.zeros(n, dtype=np.float32)
    stem4_overlap = np.zeros(n, dtype=np.float32)
    stem4_q_cov = np.zeros(n, dtype=np.float32)
    stem4_jaccard = np.zeros(n, dtype=np.float32)
    dig_overlap = np.zeros(n, dtype=np.float32)
    dig_q_cov = np.zeros(n, dtype=np.float32)
    dig_mismatch = np.zeros(n, dtype=np.float32)
    first_q_in_t = np.zeros(n, dtype=np.float32)
    last_q_in_t = np.zeros(n, dtype=np.float32)
    q_n_words = np.zeros(n, dtype=np.float32)
    t_n_words = np.zeros(n, dtype=np.float32)
    q_has_latin = np.zeros(n, dtype=np.float32)
    t_has_latin = np.zeros(n, dtype=np.float32)
    latin_overlap = np.zeros(n, dtype=np.float32)

    for i in range(n):
        q = queries[i].lower().strip()
        t = titles[i].lower().strip()
        if not q or not t:
            continue

        if q == t:
            exact_match[i] = 1.0
        if q in t:
            q_in_t[i] = 1.0
        if t in q:
            t_in_q[i] = 1.0
        if t.startswith(q):
            t_starts_q[i] = 1.0

        qt = TOKEN_RE.findall(q)
        tt = TOKEN_RE.findall(t)
        q_n_words[i] = len(qt)
        t_n_words[i] = len(tt)
        if not qt or not tt:
            continue

        qs = set(qt)
        ts = set(tt)
        inter = len(qs & ts)
        union = len(qs | ts)
        tok_overlap[i] = inter
        tok_q_cov[i] = inter / len(qs)
        tok_t_prec[i] = inter / len(ts)
        tok_jaccard[i] = inter / union

        # 4-char prefix stems (great for Russian morphology)
        q4 = {w[:4] if len(w) > 4 else w for w in qs}
        t4 = {w[:4] if len(w) > 4 else w for w in ts}
        inter4 = len(q4 & t4)
        stem4_overlap[i] = inter4
        stem4_q_cov[i] = inter4 / len(q4)
        stem4_jaccard[i] = inter4 / len(q4 | t4)

        if qt[0][:4] in t4:
            first_q_in_t[i] = 1.0
        if qt[-1][:4] in t4:
            last_q_in_t[i] = 1.0

        qd = set(DIGIT_RE.findall(q))
        td = set(DIGIT_RE.findall(t))
        if qd:
            di = len(qd & td)
            dig_overlap[i] = di
            dig_q_cov[i] = di / len(qd)
            if di == 0:
                dig_mismatch[i] = 1.0

        ql = set(LATIN_RE.findall(q))
        tl = set(LATIN_RE.findall(t))
        if ql:
            q_has_latin[i] = 1.0
        if tl:
            t_has_latin[i] = 1.0
        if ql and tl:
            latin_overlap[i] = len(ql & tl) / len(ql)

    return {
        "txt_exact_match": exact_match,
        "txt_q_in_t": q_in_t,
        "txt_t_in_q": t_in_q,
        "txt_t_starts_q": t_starts_q,
        "txt_tok_overlap": tok_overlap,
        "txt_tok_q_cov": tok_q_cov,
        "txt_tok_t_prec": tok_t_prec,
        "txt_tok_jaccard": tok_jaccard,
        "txt_stem4_overlap": stem4_overlap,
        "txt_stem4_q_cov": stem4_q_cov,
        "txt_stem4_jaccard": stem4_jaccard,
        "txt_dig_overlap": dig_overlap,
        "txt_dig_q_cov": dig_q_cov,
        "txt_dig_mismatch": dig_mismatch,
        "txt_first_q_in_t": first_q_in_t,
        "txt_last_q_in_t": last_q_in_t,
        "txt_q_n_words": q_n_words,
        "txt_t_n_words": t_n_words,
        "txt_q_has_latin": q_has_latin,
        "txt_t_has_latin": t_has_latin,
        "txt_latin_overlap": latin_overlap,
    }


def add_text_features(df: pl.DataFrame, fit_mask: np.ndarray | None = None) -> pl.DataFrame:
    """Compute lexical and TF-IDF (word + char_wb) cosine similarity features on (query, title).

    Deduplicates unique queries, titles, and (query, title) pairs for speed.
    """
    q_series = df["query"].fill_null("")
    t_series = df["title"].fill_null("")

    # Fast Polars string stats
    df = df.with_columns(
        pl.col("query").fill_null("").str.len_chars().cast(pl.Float32).alias("txt_q_len"),
        pl.col("title").fill_null("").str.len_chars().cast(pl.Float32).alias("txt_t_len"),
        pl.col("title").fill_null("").str.contains(r"\[скрыто\]").cast(pl.Float32).alias("txt_t_has_hidden"),
        pl.col("title").fill_null("").str.contains(r"\d").cast(pl.Float32).alias("txt_t_has_digits"),
        pl.col("query").fill_null("").str.contains(r"\d").cast(pl.Float32).alias("txt_q_has_digits"),
    ).with_columns(
        (pl.col("txt_t_len") / (pl.col("txt_q_len") + 1.0)).cast(pl.Float32).alias("txt_len_ratio"),
    )

    # Deduplicate (query, title) pairs for lexical + TF-IDF cosine
    pairs_df = df.select(["query", "title"]).with_row_index("_row_id")
    uniq_pairs = pairs_df.select(["query", "title"]).unique(maintain_order=False).with_row_index("_pair_id")

    u_queries = uniq_pairs["query"].fill_null("").to_list()
    u_titles = uniq_pairs["title"].fill_null("").to_list()

    # 1. Lexical features on unique pairs
    lex_dict = _compute_lexical_for_unique_pairs(u_queries, u_titles)

    # 2. Word TF-IDF cosine similarity (captures IDF weighting of rare tokens)
    uniq_q_vocab = df.filter(pl.Series(fit_mask))["query"].fill_null("").unique().to_list() if fit_mask is not None else q_series.unique().to_list()
    uniq_t_vocab = df.filter(pl.Series(fit_mask))["title"].fill_null("").unique().to_list() if fit_mask is not None else t_series.unique().to_list()

    word_vec = TfidfVectorizer(
        lowercase=True,
        token_pattern=r"[а-яёa-z0-9]+",
        ngram_range=(1, 2),
        min_df=2,
        max_features=200_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    word_vec.fit(uniq_t_vocab + uniq_q_vocab)

    # Transform unique queries and unique titles separately, then gather for unique pairs
    all_u_q = list(set(u_queries))
    all_u_t = list(set(u_titles))
    q2idx = {s: i for i, s in enumerate(all_u_q)}
    t2idx = {s: i for i, s in enumerate(all_u_t)}
    pair_q_idx = np.fromiter((q2idx[s] for s in u_queries), dtype=np.int32, count=len(u_queries))
    pair_t_idx = np.fromiter((t2idx[s] for s in u_titles), dtype=np.int32, count=len(u_titles))

    Q_w = word_vec.transform(all_u_q)
    T_w = word_vec.transform(all_u_t)

    # Compute dot products in chunks to keep RAM low
    word_cos = np.empty(len(u_queries), dtype=np.float32)
    chunk = 200_000
    for start in range(0, len(u_queries), chunk):
        end = min(start + chunk, len(u_queries))
        word_cos[start:end] = np.asarray(
            Q_w[pair_q_idx[start:end]].multiply(T_w[pair_t_idx[start:end]]).sum(axis=1)
        ).ravel()
    del Q_w, T_w

    # 3. Char n-gram TF-IDF cosine (captures Russian morphology & typos like лепучка/липучка!)
    char_vec = TfidfVectorizer(
        lowercase=True,
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_features=150_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    char_vec.fit(uniq_t_vocab[:500_000] + uniq_q_vocab)
    Q_c = char_vec.transform(all_u_q)
    T_c = char_vec.transform(all_u_t)

    char_cos = np.empty(len(u_queries), dtype=np.float32)
    for start in range(0, len(u_queries), chunk):
        end = min(start + chunk, len(u_queries))
        char_cos[start:end] = np.asarray(
            Q_c[pair_q_idx[start:end]].multiply(T_c[pair_t_idx[start:end]]).sum(axis=1)
        ).ravel()
    del Q_c, T_c

    lex_dict["txt_word_tfidf_cos"] = word_cos
    lex_dict["txt_char_tfidf_cos"] = char_cos

    feat_pairs = uniq_pairs.select(["query", "title"]).with_columns(
        [pl.Series(k, v) for k, v in lex_dict.items()]
    )

    df = df.join(feat_pairs, on=["query", "title"], how="left")
    df = df.with_columns(
        (pl.col("txt_t_n_words") / (pl.col("txt_q_n_words") + 1.0)).cast(pl.Float32).alias("txt_word_ratio")
    )
    return df
