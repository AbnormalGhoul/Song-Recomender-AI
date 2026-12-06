"""Streamlit interface for the song recommenders."""

import logging
from tarfile import TarError

import streamlit as st
from py4j.protocol import Py4JError
from pymongo.errors import PyMongoError
from pyspark.errors import PySparkException

from src.config import DEFAULT_RECOMMENDATION_COUNT
from src.data_handling.ingest import ensure_song_catalog
from src.database.database import SongDatabase
from src.recommenders.dbscan import DBSCANRecommender
from src.recommenders.gmm_spark import SparkGMMRecommender
from src.recommenders.hierarchical import HierarchicalRecommender
from src.recommenders.knn_spark import SparkKNNRecommender
from src.spark.export_parquet import clean_songs
from src.spark.session import get_spark, read_mongo_songs


LOGGER = logging.getLogger(__name__)
RECOMMENDERS = {
    "KNN": SparkKNNRecommender,
    "DBSCAN": DBSCANRecommender,
    "GMM": SparkGMMRecommender,
    "Hierarchical": HierarchicalRecommender,
}
EXAMPLE_SONGS = (
    ("Life's Blood", "Eighteen Visions"),
    ("Watchie Watchie", "George Nooks"),
    ("Mood Ring", "Paul Thorn"),
    ("Love Island (LP Version)", "Eumir Deodato"),
    ("I'm Back", "Eminem"),
)


@st.cache_resource(show_spinner="Preparing the song catalog…")
def prepare_catalog() -> None:
    """Prepare the catalog once after a successful startup check."""
    ensure_song_catalog()


@st.cache_resource(show_spinner=False)
def get_recommender(algorithm: str):
    """Fit each selected model once against the MongoDB catalog."""
    with st.spinner("Starting Spark…"):
        spark = get_spark("SongRecommender-Streamlit")

    with st.spinner(f"Training {algorithm} on the song catalog…"):
        if algorithm == "DBSCAN":
            return DBSCANRecommender(spark=spark).fit_from_mongodb()

        songs = clean_songs(read_mongo_songs(spark))
        return RECOMMENDERS[algorithm]().fit(songs)


def main() -> None:
    st.set_page_config(page_title="Song Recommender")
    st.title("Song Recommender")

    try:
        prepare_catalog()
    except PyMongoError:
        st.error(
            "Could not prepare the song catalog in MongoDB. "
            "Check the connection and permissions."
        )
        st.button("Retry")
        return
    except (EOFError, OSError, TarError, ValueError) as error:
        st.error(
            f"{error} Place Million Song Dataset HDF5 files or a tar archive in data/."
        )
        st.button("Retry")
        return

    form_column, examples_column = st.columns([3, 2])
    with form_column.form("recommendation_request"):
        title = st.text_input("Song title")
        artist = st.text_input("Artist")
        algorithm = st.selectbox(
            "Algorithm",
            tuple(RECOMMENDERS),
            help="The first DBSCAN search can take several minutes while it builds clusters.",
        )
        count = st.number_input(
            "Number of recommendations",
            min_value=1,
            value=DEFAULT_RECOMMENDATION_COUNT,
            step=1,
        )
        submitted = st.form_submit_button("Get recommendations", type="primary")

    with examples_column:
        st.subheader("Try these songs")
        for example_title, example_artist in EXAMPLE_SONGS:
            st.markdown(f"- {example_title} - {example_artist}")

    if not submitted:
        return

    title = title.strip()
    artist = artist.strip()
    if not title or not artist:
        st.error("Enter both a song title and an artist.")
        return

    try:
        with SongDatabase() as database:
            seed = database.find_by_title_artist(title, artist)
        if seed is None:
            st.warning("No song matched that title and artist in the catalog.")
            return

        song_id = seed.get("song_id")
        if not song_id:
            st.error("This song is missing its ID in the catalog.")
            return

        recommender = get_recommender(algorithm)
        with st.spinner(f"Finding similar songs with {algorithm}…"):
            recommendations = recommender.recommend(song_id, n=count)
            if isinstance(recommender, SparkGMMRecommender):
                recommendations = recommendations.toPandas()
    except ValueError as error:
        st.error(str(error))
        return
    except (OSError, Py4JError, PyMongoError, PySparkException, RuntimeError):
        LOGGER.exception("Could not run %s recommendations", algorithm)
        st.error(f"Could not run {algorithm}. See the Streamlit terminal for details.")
        return

    st.text(f"{seed.get('title') or title} by {seed.get('artist') or artist} · {algorithm}")
    if recommendations.empty:
        st.info(f"{algorithm} found no similar songs for this track. Try another algorithm or song.")
        return

    columns = {"title": "Song", "artist": "Artist"}
    if algorithm == "KNN":
        columns["cosine_similarity"] = "Cosine similarity"
    if algorithm == "GMM":
        columns["distance"] = "Distance"
    results = recommendations.reindex(columns=list(columns)).rename(columns=columns)
    results.insert(0, "Rank", range(1, len(results) + 1))
    st.dataframe(results, hide_index=True)


if __name__ == "__main__":
    main()
