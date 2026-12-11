"""Content-based movie recommendation engine built on movies.pkl."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass(frozen=True)
class MovieRecommendation:
    """A single recommended movie with similarity metadata."""

    rank: int
    movie_id: int
    title: str
    match_score: float
    shared_terms: list[str]
    tags_preview: str


@dataclass
class RecommenderIndex:
    """Precomputed TF-IDF index over the movie catalog."""

    movies: pd.DataFrame
    vectorizer: TfidfVectorizer
    tfidf_matrix: csr_matrix
    feature_names: np.ndarray


def load_movies_dataframe(pkl_path: str | Path = "movies.pkl") -> pd.DataFrame:
    """Load and normalize the movies dataframe from a pickle file."""
    with open(pkl_path, "rb") as file_handle:
        df = pickle.load(file_handle)

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected movies.pkl to contain a pandas DataFrame.")

    required_cols = {"movie_id", "title", "tags"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"movies.pkl is missing required columns: {sorted(missing)}")

    cleaned = df[["movie_id", "title", "tags"]].copy()
    cleaned["title"] = cleaned["title"].astype(str)
    cleaned["tags"] = cleaned["tags"].fillna("").astype(str)
    cleaned = cleaned.drop_duplicates(subset=["title"]).reset_index(drop=True)
    return cleaned


def build_recommender_index(movies: pd.DataFrame) -> RecommenderIndex:
    """Build a TF-IDF vector space index from movie tags."""
    vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(movies["tags"])
    feature_names = vectorizer.get_feature_names_out()
    return RecommenderIndex(
        movies=movies,
        vectorizer=vectorizer,
        tfidf_matrix=tfidf_matrix,
        feature_names=feature_names,
    )


def extract_top_terms(index: RecommenderIndex, row_idx: int, top_k: int = 6) -> list[str]:
    """Return the highest-weighted TF-IDF terms for a movie."""
    row_vec = index.tfidf_matrix[row_idx]
    if row_vec.nnz == 0:
        return []
    sorted_order = np.argsort(row_vec.data)[::-1][:top_k]
    return [str(index.feature_names[row_vec.indices[i]]) for i in sorted_order]


def get_recommendations(
    index: RecommenderIndex,
    movie_title: str,
    top_n: int = 6,
    min_score: float = 0.0,
) -> list[MovieRecommendation]:
    """Compute top-N similar movies for the given title."""
    matches = index.movies.index[index.movies["title"] == movie_title].tolist()
    if not matches:
        return []

    source_idx = matches[0]
    source_vec = index.tfidf_matrix[source_idx]
    similarities = cosine_similarity(source_vec, index.tfidf_matrix).flatten()

    # Sort descending and exclude the source movie itself
    ranked_indices = np.argsort(similarities)[::-1]
    source_terms = set(index.movies.at[source_idx, "tags"].split())

    results: list[MovieRecommendation] = []
    for candidate_idx in ranked_indices:
        if candidate_idx == source_idx:
            continue
        score_pct = float(similarities[candidate_idx] * 100.0)
        if score_pct < min_score:
            break

        candidate_tags = index.movies.at[candidate_idx, "tags"]
        candidate_terms = set(candidate_tags.split())
        shared = sorted(
            (source_terms & candidate_terms),
            key=lambda term: len(term),
            reverse=True,
        )
        # Filter out very short/noisy tokens
        shared_clean = [t for t in shared if len(t) > 2][:5]

        results.append(
            MovieRecommendation(
                rank=len(results) + 1,
                movie_id=int(index.movies.at[candidate_idx, "movie_id"]),
                title=str(index.movies.at[candidate_idx, "title"]),
                match_score=round(score_pct, 1),
                shared_terms=shared_clean,
                tags_preview=candidate_tags[:180].strip(),
            )
        )
        if len(results) >= top_n:
            break

    return results


MOOD_SYNONYMS = {
    "feel good": "comedy family animation feelgood",
    "feel-good": "comedy family animation",
    "happy": "comedy family music adventure",
    "funny": "comedy humor parody",
    "scary": "horror thriller ghost murder",
    "spooky": "horror mystery supernatural",
    "sad": "drama romance tragedy",
    "mind bending": "sciencefiction mystery dream time",
    "mind-bending": "sciencefiction mystery dream time",
    "epic": "adventure action fantasy war",
    "chill": "comedy romance music slice",
}


def search_catalog_by_keyword(
    index: RecommenderIndex,
    query: str,
    limit: int = 24,
) -> pd.DataFrame:
    """Search the movie catalog by title, actor/director name (with spaces), or mood/theme."""
    raw = query.strip().lower()
    if not raw:
        return index.movies.head(limit)

    expanded = MOOD_SYNONYMS.get(raw, raw)
    nospace = raw.replace(" ", "")
    tokens = [t for t in expanded.split() if len(t) > 1]

    titles_lower = index.movies["title"].str.lower()
    tags_lower = index.movies["tags"].str.lower()

    title_exact = titles_lower.str.contains(raw, regex=False)
    actor_or_tag_exact = tags_lower.str.contains(nospace, regex=False) | tags_lower.str.contains(
        raw, regex=False
    )

    # Token overlap score across title + tags
    token_hits = np.zeros(len(index.movies), dtype=int)
    for tok in tokens:
        stem = tok[:5] if len(tok) > 5 else tok
        token_hits += (
            titles_lower.str.contains(tok, regex=False)
            | tags_lower.str.contains(stem, regex=False)
        ).to_numpy(dtype=int)

    # TF-IDF similarity against the query for mood/theme ranking
    query_vec = index.vectorizer.transform([expanded])
    tfidf_scores = cosine_similarity(query_vec, index.tfidf_matrix).flatten()

    combined_score = (
        title_exact.to_numpy(dtype=float) * 5.0
        + actor_or_tag_exact.to_numpy(dtype=float) * 4.0
        + token_hits.astype(float) * 1.5
        + tfidf_scores * 2.0
    )

    matched_mask = combined_score > 0.05
    if not matched_mask.any():
        return index.movies.iloc[0:0].copy()

    ranked_idx = np.argsort(combined_score)[::-1]
    top_idx = [i for i in ranked_idx if matched_mask[i]][:limit]
    return index.movies.iloc[top_idx].copy()
