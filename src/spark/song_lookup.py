"""Shared seed-song lookup for Spark recommender jobs."""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def find_song_id(
    songs: DataFrame,
    *,
    song_id: str | None = None,
    title: str | None = None,
    artist: str | None = None,
) -> str:
    """Find a seed song by ID or by case-insensitive title and artist."""
    if song_id is not None:
        row = songs.filter(F.col("song_id") == song_id).select("song_id").first()
        if row is None:
            raise SystemExit(f"Song ID '{song_id}' not found.")
        return row.song_id

    if title is None or artist is None:
        raise ValueError("Provide either song_id or both title and artist.")

    matches = (
        songs.filter(
            (F.lower(F.trim("title")) == title.strip().lower())
            & (F.lower(F.trim("artist")) == artist.strip().lower())
        )
        .select("song_id")
        .distinct()
        .limit(5)
        .collect()
    )
    if not matches:
        raise SystemExit(f"Song '{title}' by '{artist}' not found.")
    if len(matches) > 1:
        ids = ", ".join(row.song_id for row in matches)
        raise SystemExit(
            f"More than one song matched. Run again with --song-id. Matching IDs: {ids}"
        )
    return matches[0].song_id
