"""Movie poster fetching with uniform 2:3 sizing and local fallback."""

from __future__ import annotations

from io import BytesIO
import os
import textwrap
from urllib.parse import quote

from PIL import Image, ImageDraw, ImageFont
import requests

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
    )
}


def _normalize_amazon_poster(url: str) -> str:
    """Request a uniform 400x600 (2:3) poster variant from Amazon/IMDb CDN."""
    if "._V1_" in url and url.endswith(".jpg"):
        base = url.split("._V1_")[0]
        return f"{base}._V1_QL75_UX400_CR0,0,400,600_.jpg"
    return url


def fetch_poster_url(movie_id: int, title: str, tmdb_api_key: str = "") -> str | None:
    """Fetch a movie poster URL from TMDB (if key provided) or IMDb suggestion API."""
    if tmdb_api_key.strip():
        try:
            resp = requests.get(
                f"https://api.themoviedb.org/3/movie/{movie_id}",
                params={"api_key": tmdb_api_key.strip(), "language": "en-US"},
                timeout=3,
            )
            if resp.status_code == 200:
                poster_path = resp.json().get("poster_path")
                if poster_path:
                    return f"https://image.tmdb.org/t/p/w500{poster_path}"
        except requests.RequestException:
            pass

    # Keyless lookup via IMDb public suggestion endpoint
    clean_query = title.strip().lower()
    if not clean_query:
        return None
    first_char = clean_query[0] if clean_query[0].isalnum() else "x"

    try:
        resp = requests.get(
            f"https://v3.sg.media-imdb.com/suggestion/{first_char}/{quote(clean_query)}.json",
            headers=_HEADERS,
            timeout=3.5,
        )
        if resp.status_code == 200:
            items = resp.json().get("d", [])
            # Prefer exact/movie match with an image
            for item in items:
                if item.get("qid") in {"movie", "tvMovie", "video"} and "i" in item:
                    img_url = item["i"].get("imageUrl")
                    if img_url:
                        return _normalize_amazon_poster(img_url)
            # Fallback to any item with an image
            for item in items:
                if "i" in item and item["i"].get("imageUrl"):
                    return _normalize_amazon_poster(item["i"]["imageUrl"])
    except requests.RequestException:
        pass

    return None


def make_fallback_poster(title: str, width: int = 400, height: int = 600) -> bytes:
    """Generate a minimalist 2:3 poster image when no remote poster is available."""
    img = Image.new("RGB", (width, height), color=(20, 20, 24))
    draw = ImageDraw.Draw(img)

    draw.rectangle(
        [(16, 16), (width - 17, height - 17)],
        outline=(52, 52, 60),
        width=2,
    )

    try:
        font_title = ImageFont.truetype("arial.ttf", 28)
        font_sub = ImageFont.truetype("arial.ttf", 14)
    except OSError:
        font_title = ImageFont.load_default(size=28)
        font_sub = ImageFont.load_default(size=14)

    wrapped = textwrap.wrap(title, width=18)[:4]
    line_height = 36
    total_text_h = len(wrapped) * line_height
    start_y = (height - total_text_h) // 2

    for i, line in enumerate(wrapped):
        bbox = draw.textbbox((0, 0), line, font=font_title)
        text_w = bbox[2] - bbox[0]
        x = (width - text_w) // 2
        y = start_y + i * line_height
        draw.text((x, y), line, fill=(244, 244, 245), font=font_title)

    label = "POSTER UNAVAILABLE"
    bbox = draw.textbbox((0, 0), label, font=font_sub)
    label_w = bbox[2] - bbox[0]
    draw.text(((width - label_w) // 2, height - 48), label, fill=(113, 113, 122), font=font_sub)

    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def get_tmdb_key_from_env() -> str:
    """Read optional TMDB API key from environment if configured."""
    return os.environ.get("TMDB_API_KEY", "")
