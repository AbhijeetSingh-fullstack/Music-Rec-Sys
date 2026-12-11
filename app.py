"""CineMatch — Modern minimalist movie recommender matching the dark/amber layout."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random
from typing import Any

import streamlit as st

from posters import fetch_poster_url, get_tmdb_key_from_env, make_fallback_poster
from recommender import (
    MovieRecommendation,
    RecommenderIndex,
    build_recommender_index,
    extract_top_terms,
    get_recommendations,
    load_movies_dataframe,
    search_catalog_by_keyword,
)

RECOMMENDATION_COUNT = 5
GRID_PAGE_SIZE = 15

MOOD_TO_SEED = {
    "For you": None,
    "Feel-good": "Toy Story",
    "Thriller": "The Dark Knight",
    "Sci-fi": "Inception",
}

DISCOVER_CATEGORIES = {
    "All": "",
    "Action": "action",
    "Sci-fi": "sciencefict",
    "Thriller": "thriller",
    "Comedy": "comedi",
    "Drama": "drama",
    "Animation": "anim",
}

POPULAR_PEOPLE = [
    "Christopher Nolan",
    "Chris Hemsworth",
    "Leonardo DiCaprio",
    "Robert Downey Jr",
    "Scarlett Johansson",
    "Brad Pitt",
    "Johnny Depp",
    "Will Smith",
    "Morgan Freeman",
    "Matt Damon",
    "Denzel Washington",
    "Steven Spielberg",
    "James Cameron",
    "Quentin Tarantino",
    "Ridley Scott",
    "Mark Ruffalo",
    "Natalie Portman",
    "Anne Hathaway",
    "Hugh Jackman",
]

MOOD_LIST = [
    "Feel-good",
    "Happy",
    "Funny",
    "Scary",
    "Spooky",
    "Sad",
    "Mind-bending",
    "Epic",
    "Chill",
    "Time travel",
    "Space",
    "Superhero",
    "Detective",
    "Romance",
]


@st.cache_resource(show_spinner="Loading movie catalog...")
def get_index() -> RecommenderIndex:
    """Load movies.pkl and build the TF-IDF similarity index once."""
    movies_path = Path(__file__).resolve().parent / "movies.pkl"
    movies = load_movies_dataframe(movies_path)
    return build_recommender_index(movies)


def get_tmdb_key() -> str:
    """Read optional TMDB API key from st.secrets or environment."""
    try:
        secret_key = st.secrets.get("TMDB_API_KEY", "")
        if secret_key:
            return str(secret_key)
    except Exception:
        pass
    return get_tmdb_key_from_env()


def prefetch_posters(items: list[tuple[int, str]], tmdb_key: str) -> dict[int, str | bytes]:
    """Fetch a batch of movie posters concurrently."""
    if not items:
        return {}
    results: dict[int, str | bytes] = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {
            mid: pool.submit(fetch_poster_url, mid, title, tmdb_key)
            for mid, title in items
        }
        for mid, title in items:
            url = futures[mid].result()
            results[mid] = url if url else make_fallback_poster(title)
    return results


@st.cache_data(ttl=86400, max_entries=250, show_spinner=False)
def get_posters_batch(
    items_tuple: tuple[tuple[int, str], ...],
    tmdb_key: str,
) -> dict[int, str | bytes]:
    """Cached concurrent poster fetch for a batch of (movie_id, title) pairs."""
    return prefetch_posters(list(items_tuple), tmdb_key)


def init_state(all_titles: list[str]) -> None:
    """Initialize session state keys once."""
    default_title = "Inception" if "Inception" in all_titles else all_titles[0]
    st.session_state.setdefault("selected_movie", default_title)
    st.session_state.setdefault("watchlist", [])
    st.session_state.setdefault("history", [default_title])
    st.session_state.setdefault("dismissed_ids", set())


def select_movie(title: str) -> None:
    """Set the active movie and record it in history."""
    st.session_state["selected_movie"] = title
    history: list[str] = st.session_state.get("history", [])
    if title in history:
        history.remove(title)
    history.insert(0, title)
    st.session_state["history"] = history[:20]


def build_autocomplete_options(all_titles: list[str]) -> list[str]:
    """Return unified autocomplete options: Actors/Directors, Moods, and all Movie titles."""
    actor_opts = [f"{p} (Actor)" for p in POPULAR_PEOPLE]
    mood_opts = [f"{m} (Mood)" for m in MOOD_LIST]
    return actor_opts + mood_opts + all_titles


def clean_search_value(raw: str | None) -> str:
    """Strip '(Actor)' or '(Mood)' display suffix from a selected autocomplete option."""
    if not raw:
        return ""
    val = raw.strip()
    for suffix in (" (Actor)", " (Mood)"):
        if val.endswith(suffix):
            return val[: -len(suffix)]
    return val


def on_top_search_change() -> None:
    """Handle selection or custom typed entry from the Home autocomplete bar."""
    query = clean_search_value(st.session_state.get("top_movie_search"))
    if not query:
        return
    index = get_index()
    all_titles = index.movies["title"].tolist()
    if query in all_titles:
        select_movie(query)
        return
    matches = search_catalog_by_keyword(index, query, limit=1)
    if not matches.empty:
        select_movie(str(matches.iloc[0]["title"]))


def on_discover_search_change() -> None:
    """Handle selection or custom typed entry from the Discover autocomplete bar."""
    query = clean_search_value(st.session_state.get("discover_query"))
    if not query:
        return
    index = get_index()
    all_titles = index.movies["title"].tolist()
    if query in all_titles:
        select_movie(query)
        return
    matches = search_catalog_by_keyword(index, query, limit=1)
    if not matches.empty:
        select_movie(str(matches.iloc[0]["title"]))


def apply_quick_search(query: str, target_key: str) -> None:
    """Populate an autocomplete search box from an Actor or Mood chip."""
    if query in POPULAR_PEOPLE:
        st.session_state[target_key] = f"{query} (Actor)"
    elif query in MOOD_LIST:
        st.session_state[target_key] = f"{query} (Mood)"
    else:
        st.session_state[target_key] = query
    index = get_index()
    matches = search_catalog_by_keyword(index, query, limit=1)
    if not matches.empty:
        select_movie(str(matches.iloc[0]["title"]))


def is_in_watchlist(movie_id: int) -> bool:
    """Return True if movie_id is saved in watchlist."""
    return any(item["movie_id"] == movie_id for item in st.session_state["watchlist"])


def toggle_watchlist(movie_id: int, title: str, match_score: float | None = None) -> None:
    """Add or remove a movie from the session watchlist."""
    watchlist: list[dict[str, Any]] = st.session_state["watchlist"]
    idx = next((i for i, item in enumerate(watchlist) if item["movie_id"] == movie_id), None)
    if idx is not None:
        watchlist.pop(idx)
        st.toast(f"Removed '{title}' from watchlist", icon=":material/bookmark_remove:")
    else:
        watchlist.append({"movie_id": movie_id, "title": title, "match_score": match_score})
        st.toast(f"Added '{title}' to watchlist", icon=":material/bookmark_added:")


def dismiss_movie(movie_id: int, all_titles: list[str]) -> None:
    """Dismiss the current hero pick and switch to another title."""
    dismissed: set[int] = st.session_state.get("dismissed_ids", set())
    dismissed.add(movie_id)
    st.session_state["dismissed_ids"] = dismissed
    select_movie(random.choice(all_titles))


def inject_glass_skeuo_styles() -> None:
    """Apply a refined mix of glassmorphism and tactile skeuomorphism."""
    st.html(
        """
        <style>
        /* Ambient cinema backdrop for glassmorphism depth */
        .stApp {
            background:
                radial-gradient(circle at 18% 12%, rgba(229, 169, 60, 0.12), transparent 38%),
                radial-gradient(circle at 82% 20%, rgba(56, 189, 248, 0.10), transparent 42%),
                radial-gradient(circle at 50% 90%, rgba(139, 92, 246, 0.08), transparent 45%),
                #0B0E14;
        }

        /* Hero spotlight card: frosted glass + skeuomorphic bevel & depth */
        .st-key-hero_card,
        .st-key-discover_hero_card {
            background: linear-gradient(
                145deg,
                rgba(28, 42, 62, 0.68) 0%,
                rgba(16, 23, 36, 0.78) 100%
            ) !important;
            backdrop-filter: blur(18px) saturate(150%);
            -webkit-backdrop-filter: blur(18px) saturate(150%);
            border: 1px solid rgba(255, 255, 255, 0.14) !important;
            border-radius: 16px !important;
            box-shadow:
                0 18px 40px rgba(0, 0, 0, 0.55),
                inset 0 1px 0 rgba(255, 255, 255, 0.18),
                inset 0 -1px 0 rgba(0, 0, 0, 0.35) !important;
            padding: 0.5rem 0.75rem !important;
        }

        /* Movie poster cards: frosted glass surface + tactile inner edge */
        [class*="st-key-"][class*="_card_"] {
            background: linear-gradient(
                160deg,
                rgba(26, 33, 48, 0.62) 0%,
                rgba(15, 19, 28, 0.78) 100%
            ) !important;
            backdrop-filter: blur(14px) saturate(140%);
            -webkit-backdrop-filter: blur(14px) saturate(140%);
            border: 1px solid rgba(255, 255, 255, 0.11) !important;
            border-radius: 14px !important;
            box-shadow:
                0 10px 24px rgba(0, 0, 0, 0.45),
                inset 0 1px 0 rgba(255, 255, 255, 0.14) !important;
            transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
        }

        [class*="st-key-"][class*="_card_"]:hover {
            transform: translateY(-3px);
            border-color: rgba(245, 184, 65, 0.42) !important;
            box-shadow:
                0 16px 32px rgba(0, 0, 0, 0.6),
                0 0 18px rgba(229, 169, 60, 0.14),
                inset 0 1px 0 rgba(255, 255, 255, 0.22) !important;
        }

        /* Recessed skeuomorphic search & filter inputs */
        .st-key-top_movie_search [data-baseweb="select"] > div,
        .st-key-discover_query [data-baseweb="select"] > div {
            background: rgba(10, 13, 20, 0.78) !important;
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
            border-radius: 10px !important;
            box-shadow:
                inset 0 2px 6px rgba(0, 0, 0, 0.65),
                0 1px 0 rgba(255, 255, 255, 0.06) !important;
        }

        /* Tactile skeuomorphic buttons with specular top highlight */
        [class*="st-key-"] button[kind="primary"],
        [class*="st-key-"] a[kind="primary"] {
            background: linear-gradient(180deg, #F6C453 0%, #D99B26 100%) !important;
            color: #0B0E14 !important;
            font-weight: 600 !important;
            border: 1px solid rgba(255, 232, 168, 0.55) !important;
            box-shadow:
                0 6px 14px rgba(217, 155, 38, 0.28),
                inset 0 1px 0 rgba(255, 255, 255, 0.45),
                inset 0 -2px 0 rgba(120, 75, 10, 0.35) !important;
            transition: transform 0.1s ease, box-shadow 0.1s ease;
        }

        [class*="st-key-"] button[kind="primary"]:active,
        [class*="st-key-"] a[kind="primary"]:active {
            transform: translateY(1px);
            box-shadow:
                0 2px 6px rgba(217, 155, 38, 0.22),
                inset 0 2px 4px rgba(0, 0, 0, 0.35) !important;
        }

        [class*="st-key-"] button[kind="secondary"] {
            background: linear-gradient(
                180deg,
                rgba(42, 51, 70, 0.72) 0%,
                rgba(24, 30, 44, 0.85) 100%
            ) !important;
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.14) !important;
            box-shadow:
                0 4px 10px rgba(0, 0, 0, 0.35),
                inset 0 1px 0 rgba(255, 255, 255, 0.16),
                inset 0 -1px 0 rgba(0, 0, 0, 0.35) !important;
            transition: transform 0.1s ease, border-color 0.15s ease;
        }

        [class*="st-key-"] button[kind="secondary"]:hover {
            border-color: rgba(255, 255, 255, 0.28) !important;
        }

        [class*="st-key-"] button[kind="secondary"]:active {
            transform: translateY(1px);
            box-shadow: inset 0 2px 5px rgba(0, 0, 0, 0.5) !important;
        }

        /* Responsive mobile normalization */
        @media (max-width: 768px) {
            .st-key-hero_card,
            .st-key-discover_hero_card {
                padding: 0.75rem !important;
                border-radius: 12px !important;
            }

            .st-key-hero_card h1,
            .st-key-hero_card h2,
            .st-key-discover_hero_card h1,
            .st-key-discover_hero_card h2 {
                font-size: 1.35rem !important;
                line-height: 1.25 !important;
            }

            .st-key-hero_card img,
            .st-key-discover_hero_card img {
                max-width: 180px !important;
                margin: 0.5rem auto 0 auto !important;
                display: block !important;
                border-radius: 10px !important;
            }

            [class*="st-key-"][class*="_card_"] {
                border-radius: 12px !important;
            }

            [class*="st-key-"] button,
            [class*="st-key-"] a[kind="primary"] {
                min-height: 42px !important;
            }
        }
        </style>
        """
    )


def render_poster_grid(
    items: list[tuple[int, str, str | None]],
    posters_map: dict[int, str | bytes],
    key_prefix: str,
    columns_per_row: int = 5,
) -> None:
    """Render a responsive poster card grid (5 cols desktop, 2-3 cols tablet/mobile)."""
    selected = st.session_state.get("selected_movie")
    grid = st.grid(columns_per_row, min_column_width=155, gap="medium")
    for movie_id, title, subtitle in items:
        with grid.cell():
            with st.container(border=True, height="stretch", key=f"{key_prefix}_card_{movie_id}"):
                st.image(
                    posters_map[movie_id],
                    alt=f"Poster for {title}",
                    width="stretch",
                )
                st.markdown(f"**{title}**")
                if subtitle:
                    st.caption(subtitle)
                st.space("stretch")
                is_active = selected == title
                st.button(
                    "Selected" if is_active else "Select",
                    key=f"{key_prefix}_{movie_id}",
                    type="primary" if is_active else "secondary",
                    width="stretch",
                    on_click=select_movie,
                    args=(title,),
                )


def home_page() -> None:
    """Main Tonight's picks view matching the mockup layout."""
    index = get_index()
    all_titles = index.movies["title"].tolist()
    tmdb_key = get_tmdb_key()
    init_state(all_titles)

    autocomplete_options = build_autocomplete_options(all_titles)

    # Top row: Title on left, Autocomplete search bar + Lists popover on right
    header_col, search_col, list_col = st.columns([2, 1.2, 0.45], vertical_alignment="center")
    with header_col:
        st.title("Tonight's picks")
    with search_col:
        top_raw = st.selectbox(
            "Search movies, actors, moods",
            options=autocomplete_options,
            index=None,
            placeholder="Search movies, actors, moods...",
            label_visibility="collapsed",
            accept_new_options=True,
            key="top_movie_search",
            on_change=on_top_search_change,
        )
    with list_col:
        with st.popover("Lists", icon=":material/list:", width="stretch"):
            tab_a, tab_v = st.tabs(["Actors", "Moods"])
            with tab_a:
                with st.container(horizontal=True):
                    for person in POPULAR_PEOPLE:
                        st.button(
                            person,
                            key=f"home_pop_actor_{person}",
                            on_click=apply_quick_search,
                            args=(person, "top_movie_search"),
                        )
            with tab_v:
                with st.container(horizontal=True):
                    for mood_item in MOOD_LIST:
                        st.button(
                            mood_item,
                            key=f"home_pop_mood_{mood_item}",
                            on_click=apply_quick_search,
                            args=(mood_item, "top_movie_search"),
                        )

    top_query = clean_search_value(top_raw)
    if top_query and top_query not in all_titles:
        top_matches = search_catalog_by_keyword(index, top_query, limit=8)
        if top_matches.empty:
            st.warning(
                f"'{top_query}' is not in the dataset. Try another movie, actor, or mood.",
                icon=":material/search_off:",
            )
        else:
            st.caption(f"Matches for '{top_query}' — click any title:")
            with st.container(horizontal=True):
                for row in top_matches.itertuples():
                    mid = int(row.movie_id)
                    mtitle = str(row.title)
                    st.button(
                        mtitle,
                        key=f"top_match_{mid}",
                        type="primary"
                        if st.session_state["selected_movie"] == mtitle
                        else "secondary",
                        on_click=select_movie,
                        args=(mtitle,),
                    )

    # Mood pills row
    mood = st.pills(
        "Mood",
        options=list(MOOD_TO_SEED.keys()),
        default="For you",
        label_visibility="collapsed",
        key="home_mood_pills",
    )
    if mood and MOOD_TO_SEED.get(mood):
        seed_title = MOOD_TO_SEED[mood]
        if seed_title in all_titles and st.session_state.get("_last_mood") != mood:
            st.session_state["_last_mood"] = mood
            select_movie(seed_title)
    elif mood == "For you":
        st.session_state["_last_mood"] = "For you"

    selected_movie: str = st.session_state["selected_movie"]
    source_idx = int(index.movies.index[index.movies["title"] == selected_movie][0])
    source_id = int(index.movies.at[source_idx, "movie_id"])
    source_terms = extract_top_terms(index, source_idx, top_k=4)

    recommendations: list[MovieRecommendation] = get_recommendations(
        index=index,
        movie_title=selected_movie,
        top_n=RECOMMENDATION_COUNT + 3,
    )
    dismissed: set[int] = st.session_state.get("dismissed_ids", set())
    visible_recs = [r for r in recommendations if r.movie_id not in dismissed][:RECOMMENDATION_COUNT]

    hero_rec = visible_recs[0] if visible_recs else None
    hero_id = hero_rec.movie_id if hero_rec else source_id
    hero_title = hero_rec.title if hero_rec else selected_movie
    hero_score = hero_rec.match_score if hero_rec else 100.0
    hero_terms = hero_rec.shared_terms[:3] if hero_rec and hero_rec.shared_terms else source_terms[:3]

    batch_items = tuple(
        [(hero_id, hero_title)] + [(r.movie_id, r.title) for r in visible_recs]
    )
    posters_map = get_posters_batch(batch_items, tmdb_key)

    # Hero spotlight card
    with st.container(border=True, key="hero_card"):
        hero_info_col, hero_poster_col = st.columns([4, 1], vertical_alignment="center")
        with hero_info_col:
            st.markdown(
                f":orange[**{hero_score:.0f}% match · Because you liked {selected_movie}**]"
            )
            st.header(hero_title)
            if hero_terms:
                st.caption(" · ".join(t.capitalize() for t in hero_terms))

            st.space("small")
            with st.container(horizontal=True):
                st.link_button(
                    "Watch trailer",
                    f"https://www.themoviedb.org/movie/{hero_id}",
                    type="primary",
                    icon=":material/play_arrow:",
                )
                in_wl = is_in_watchlist(hero_id)
                st.button(
                    "In watchlist" if in_wl else "+ Watchlist",
                    key=f"hero_wl_{hero_id}",
                    on_click=toggle_watchlist,
                    args=(hero_id, hero_title, hero_score),
                )
                st.button(
                    "Not for me",
                    key=f"hero_skip_{hero_id}",
                    on_click=dismiss_movie,
                    args=(hero_id, all_titles),
                )
        with hero_poster_col:
            st.image(
                posters_map[hero_id],
                alt=f"Poster for {hero_title}",
                width="stretch",
            )

    st.space("small")
    st.subheader(f"Because you watched {selected_movie}")

    if not visible_recs:
        st.info("No recommendations available for this selection.", icon=":material/info:")
    else:
        grid_items = [
            (r.movie_id, r.title, f"{r.match_score:.0f}% match") for r in visible_recs
        ]
        render_poster_grid(grid_items, posters_map, key_prefix="home_rec")


def discover_page() -> None:
    """Browse and select movies from a responsive poster grid, with instant details & 5 recommendations."""
    index = get_index()
    all_titles = index.movies["title"].tolist()
    tmdb_key = get_tmdb_key()
    init_state(all_titles)

    st.title("Discover")
    st.caption("Type a movie name or select one from the grid to view its details and 5 recommendations.")

    autocomplete_options = build_autocomplete_options(all_titles)

    search_col, cat_col = st.columns([2, 3], vertical_alignment="bottom")
    with search_col:
        discover_raw = st.selectbox(
            "Search movies, actors, or moods",
            options=autocomplete_options,
            index=None,
            placeholder="Type a movie, actor, or mood...",
            label_visibility="collapsed",
            accept_new_options=True,
            key="discover_query",
            on_change=on_discover_search_change,
        )
    with cat_col:
        category = st.pills(
            "Category",
            options=list(DISCOVER_CATEGORIES.keys()),
            default="All",
            label_visibility="collapsed",
            key="discover_category",
        )

    with st.expander("Browse lists: Actors & Directors, Moods", icon=":material/list:"):
        dir_actors, dir_moods = st.tabs(["Actors & directors", "Moods & themes"])
        with dir_actors:
            st.caption("Click an actor or director to see their movies:")
            with st.container(horizontal=True):
                for person in POPULAR_PEOPLE:
                    st.button(
                        person,
                        key=f"dir_actor_{person}",
                        on_click=apply_quick_search,
                        args=(person, "discover_query"),
                    )
        with dir_moods:
            st.caption("Click a mood or theme to explore matching movies:")
            with st.container(horizontal=True):
                for mood_item in MOOD_LIST:
                    st.button(
                        mood_item,
                        key=f"dir_mood_{mood_item}",
                        on_click=apply_quick_search,
                        args=(mood_item, "discover_query"),
                    )

    selected_movie: str = st.session_state["selected_movie"]
    source_idx = int(index.movies.index[index.movies["title"] == selected_movie][0])
    source_id = int(index.movies.at[source_idx, "movie_id"])
    source_tags = str(index.movies.at[source_idx, "tags"])
    source_terms = extract_top_terms(index, source_idx, top_k=5)

    recs = get_recommendations(
        index=index,
        movie_title=selected_movie,
        top_n=RECOMMENDATION_COUNT,
    )

    # Filter grid items
    df = index.movies
    q = clean_search_value(discover_raw)
    if q:
        df = search_catalog_by_keyword(index, q, limit=30)

        total_matches = len(df)
        if total_matches == 0:
            st.warning(
                f"'{q}' is not in the dataset. Try another movie, actor, or mood.",
                icon=":material/search_off:",
            )
        else:
            st.caption(
                f"Found {total_matches} matching movie(s) in the catalog — click one to view details & recommendations:"
            )
            quick_matches = df.head(12)
            with st.container(horizontal=True):
                for row in quick_matches.itertuples():
                    mid = int(row.movie_id)
                    mtitle = str(row.title)
                    st.button(
                        mtitle,
                        key=f"discover_match_{mid}",
                        type="primary"
                        if st.session_state["selected_movie"] == mtitle
                        else "secondary",
                        on_click=select_movie,
                        args=(mtitle,),
                    )
    elif category and DISCOVER_CATEGORIES.get(category):
        df = df[df["tags"].str.contains(DISCOVER_CATEGORIES[category], regex=False)]

    subset = df.head(GRID_PAGE_SIZE)
    grid_items = [(int(row.movie_id), str(row.title), None) for row in subset.itertuples()]

    # Prefetch posters for selected movie, its 5 recommendations, and the browse grid
    all_poster_keys = tuple(
        [(source_id, selected_movie)]
        + [(r.movie_id, r.title) for r in recs]
        + [(mid, title) for mid, title, _ in grid_items]
    )
    posters_map = get_posters_batch(all_poster_keys, tmdb_key)

    # 1. Selected movie details card
    with st.container(border=True, key="discover_hero_card"):
        poster_col, info_col = st.columns([1, 4], vertical_alignment="center")
        with poster_col:
            st.image(
                posters_map[source_id],
                alt=f"Poster for {selected_movie}",
                width="stretch",
            )
        with info_col:
            st.markdown(":orange[**Selected movie details**]")
            st.header(selected_movie)
            if source_terms:
                st.markdown(" ".join(f":gray-badge[{term}]" for term in source_terms))
            if source_tags:
                snippet = source_tags[:220].strip()
                if len(source_tags) > 220:
                    snippet += "..."
                st.caption(snippet)
            st.space("small")
            with st.container(horizontal=True):
                st.link_button(
                    "Watch trailer",
                    f"https://www.themoviedb.org/movie/{source_id}",
                    type="primary",
                    icon=":material/play_arrow:",
                )
                in_wl = is_in_watchlist(source_id)
                st.button(
                    "In watchlist" if in_wl else "+ Watchlist",
                    key=f"discover_wl_{source_id}",
                    on_click=toggle_watchlist,
                    args=(source_id, selected_movie, None),
                )

    # 2. 5 recommendations for the selected movie
    st.space("small")
    st.subheader(f"Recommended for {selected_movie}")
    if recs:
        rec_items = [(r.movie_id, r.title, f"{r.match_score:.0f}% match") for r in recs]
        render_poster_grid(rec_items, posters_map, key_prefix="discover_rec")
    else:
        st.info("No recommendations found for this movie.", icon=":material/info:")

    # 3. Browse & select from the grid
    st.space("medium")
    st.subheader("Browse catalog")
    if not grid_items:
        st.info("No movies matched your filter.", icon=":material/search_off:")
        return

    render_poster_grid(grid_items, posters_map, key_prefix="discover_pick")


def watchlist_page() -> None:
    """Saved watchlist movies."""
    index = get_index()
    all_titles = index.movies["title"].tolist()
    tmdb_key = get_tmdb_key()
    init_state(all_titles)

    st.title("Watchlist")
    watchlist: list[dict[str, Any]] = st.session_state["watchlist"]
    if not watchlist:
        st.info(
            "Your watchlist is empty. Click '+ Watchlist' on any spotlight pick to save it.",
            icon=":material/bookmark_border:",
        )
        return

    items = [
        (
            int(item["movie_id"]),
            str(item["title"]),
            f"{item['match_score']:.0f}% match" if item.get("match_score") else None,
        )
        for item in watchlist
    ]
    posters_map = get_posters_batch(
        tuple((mid, title) for mid, title, _ in items),
        tmdb_key,
    )
    render_poster_grid(items, posters_map, key_prefix="wl_pick")


def history_page() -> None:
    """Recently explored movies."""
    index = get_index()
    all_titles = index.movies["title"].tolist()
    tmdb_key = get_tmdb_key()
    init_state(all_titles)

    st.title("History")
    history: list[str] = st.session_state.get("history", [])
    if not history:
        st.info("No viewing history yet.", icon=":material/history:")
        return

    items: list[tuple[int, str, str | None]] = []
    for title in history:
        matches = index.movies.index[index.movies["title"] == title].tolist()
        if matches:
            mid = int(index.movies.at[matches[0], "movie_id"])
            items.append((mid, title, "Recently explored"))

    posters_map = get_posters_batch(
        tuple((mid, title) for mid, title, _ in items),
        tmdb_key,
    )
    render_poster_grid(items, posters_map, key_prefix="hist_pick")


st.set_page_config(
    page_title="CineMatch — Movie recommender",
    page_icon=":material/movie:",
    layout="wide",
)
inject_glass_skeuo_styles()

with st.sidebar:
    st.subheader("CineMatch", icon=":material/movie:")

pg = st.navigation(
    [
        st.Page(home_page, title="Home", icon=":material/home:"),
        st.Page(discover_page, title="Discover", icon=":material/explore:"),
        st.Page(watchlist_page, title="Watchlist", icon=":material/bookmark:"),
        st.Page(history_page, title="History", icon=":material/history:"),
    ]
)
pg.run()
