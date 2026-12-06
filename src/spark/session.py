"""Create a SparkSession wired to the project's MongoDB instance."""

import os
import shutil
import sys
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession

from src.config import (
    MONGO_SPARK_PACKAGE,
    MONGODB_COLLECTION,
    MONGODB_DATABASE,
    MONGODB_URI,
    SPARK_MASTER,
    SPARK_SHUFFLE_PARTITIONS,
)


def _configure_local_windows_spark(*, with_mongo: bool) -> None:
    java_home = os.environ.get("JAVA_HOME")
    if not java_home or not (Path(java_home) / "bin" / "java.exe").is_file():
        java = shutil.which("java.exe")
        if java is None:
            raise ValueError("Spark needs Java. Install Java or point JAVA_HOME to a valid JDK.")
        os.environ["JAVA_HOME"] = str(Path(java).resolve().parent.parent)

    if with_mongo:
        bundled_hadoop = Path(sys.prefix) / "hadoop-windows"
        hadoop_home = Path(os.environ.get("HADOOP_HOME") or bundled_hadoop)
        if not (hadoop_home / "bin" / "winutils.exe").is_file():
            hadoop_home = bundled_hadoop
        hadoop_bin = hadoop_home / "bin"
        if not (hadoop_bin / "winutils.exe").is_file():
            raise ValueError(
                "Spark needs Hadoop's Windows tools. Set HADOOP_HOME to the directory "
                "containing bin/winutils.exe, or run the app in Docker."
            )
        os.environ["HADOOP_HOME"] = str(hadoop_home.resolve())
        path = os.environ.get("PATH", "")
        if str(hadoop_bin) not in path.split(os.pathsep):
            os.environ["PATH"] = f"{hadoop_bin}{os.pathsep}{path}"

    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)


def get_spark(app_name: str = "SongRecommender", *, with_mongo: bool = True) -> SparkSession:
    """Return a SparkSession, optionally with the MongoDB Spark Connector configured.

    Runs in local mode unless SPARK_MASTER points at a cluster.
    """
    master = SPARK_MASTER
    shuffle_partitions = SPARK_SHUFFLE_PARTITIONS
    if os.name == "nt" and (not master or master == "local" or master.startswith("local[")):
        _configure_local_windows_spark(with_mongo=with_mongo)
        master = master or "local[4]"
        if "SPARK_SHUFFLE_PARTITIONS" not in os.environ:
            shuffle_partitions = 8

    builder = (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.shuffle.partitions", shuffle_partitions)
        .config("spark.sql.parquet.compression.codec", "snappy")
    )

    if with_mongo:
        builder = (
            builder.config("spark.jars.packages", MONGO_SPARK_PACKAGE)
            .config("spark.mongodb.read.connection.uri", MONGODB_URI)
            .config("spark.mongodb.write.connection.uri", MONGODB_URI)
        )

    if master:
        builder = builder.master(master)

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


def read_mongo_songs(
    spark: SparkSession,
    database: str = MONGODB_DATABASE,
    collection: str = MONGODB_COLLECTION,
) -> DataFrame:
    """Load the songs collection from MongoDB as a Spark DataFrame."""
    return (
        spark.read.format("mongodb")
        .option("database", database)
        .option("collection", collection)
        .load()
    )
