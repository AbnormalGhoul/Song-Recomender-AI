"""Central configuration for the Song Recommender AI project."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"

MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017/")
MONGODB_DATABASE = os.getenv("MONGODB_DATABASE", "song_recommender")
MONGODB_COLLECTION = os.getenv("MONGODB_COLLECTION", "songs")

# Ingestion and recommendation defaults.
BATCH_SIZE = 500
DEFAULT_RECOMMENDATION_COUNT = 10

# Features used for clustering and similarity comparisons.
TIMBRE_COEFFICIENTS = 12
SONG_FEATURES = [
    "duration",
    "tempo",
    "loudness",
    "key",
    "mode",
    "time_signature",
    "year",
    # Keep the means before the standard deviations to match the HDF5 parser.
    "timbre_mean_01",
    "timbre_mean_02",
    "timbre_mean_03",
    "timbre_mean_04",
    "timbre_mean_05",
    "timbre_mean_06",
    "timbre_mean_07",
    "timbre_mean_08",
    "timbre_mean_09",
    "timbre_mean_10",
    "timbre_mean_11",
    "timbre_mean_12",
    "timbre_std_01",
    "timbre_std_02",
    "timbre_std_03",
    "timbre_std_04",
    "timbre_std_05",
    "timbre_std_06",
    "timbre_std_07",
    "timbre_std_08",
    "timbre_std_09",
    "timbre_std_10",
    "timbre_std_11",
    "timbre_std_12",
]
TIMBRE_FEATURES = [name for name in SONG_FEATURES if name.startswith("timbre_")]

# MongoDB indexes used to avoid duplicate songs and speed up lookups.
UNIQUE_SONG_FIELD = "track_id"

# Spark / distributed-processing settings.
PARQUET_DIR = Path(os.getenv("PARQUET_DIR", str(DATA_DIR / "parquet" / "songs")))
RESULTS_DIR = PROJECT_ROOT / "results"
SPARK_MASTER = os.getenv("SPARK_MASTER")  # e.g. "local[*]" or "spark://host:7077"
SPARK_SHUFFLE_PARTITIONS = int(os.getenv("SPARK_SHUFFLE_PARTITIONS", "64"))
MONGO_SPARK_PACKAGE = os.getenv(
    "MONGO_SPARK_PACKAGE",
    "org.mongodb.spark:mongo-spark-connector_2.12:10.4.0",
)