# Song-Recommender-AI

A Python song recommender using MongoDB and the Million Song Dataset (MSD). It recursively parses the official dataset's nested HDF5 layout and ranks songs using standardized audio-analysis features and various clustering/similarity algorithms.

## Info
**Team:**
- Itay Shemesh, DBSCAN 
- Felix Roman, KNN
- Connor Chase, GMM
- Jaden Bryant, Hierarchical Clustering

## Dataset
- **Compressed:** https://www.kaggle.com/datasets/ryanholbrook/the-million-songs-dataset
- **Full:** http://millionsongdataset.com/

## Prerequisites
- **Python 3.12**
- **MongoDB** (running locally on port 27017, or accessible via network)

## Setup & Installation

1. **Clone the repository and enter the directory:**
   ```bash
   git clone <repository_url>
   cd Song-Recomender-AI
   ```

2. **Set up a Python virtual environment:**
   ```bash
   python3.12 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install the required dependencies:**
   ```bash
   python3.12 -m pip install -r requirements.txt
   ```

4. **Start MongoDB:**
   Ensure you have a MongoDB instance running. You can run one quickly locally using Docker:
   ```bash
   docker run -d -p 27017:27017 --name mongodb mongo
   ```

5. **Download the Dataset:**
   Place your downloaded Kaggle dataset (`.h5` files, folders, or `.tar.gz` archives) inside the `data/` folder.

## Run with Docker Compose

Start MongoDB and build the app:

```bash
docker compose up -d mongo
docker compose build app
```

Compose publishes MongoDB on `localhost:27018` by default, avoiding a conflict
with a MongoDB service already using port `27017`. Set `MONGODB_HOST_PORT` to
change the host port if needed. The app container connects to MongoDB over the
Compose network on port `27017`.

Place the Million Song Dataset HDF5 files in `data/`. For a tar archive, you may also put the whole archive file there. (e.g., `data/msd.tar.gz`.)

```bash
docker compose run --rm app python -m src.data_handling.ingest --path data/[ARCHIVE.tar.gz]
docker compose run --rm app python -m src.database.validate_db
docker compose run --rm app python -m src.main --title "Song Title" --artist "Artist Name"
```

## Configuration
The application is configured using environment variables, with defaults managed in `src/config.py`:
- `MONGODB_URI`: Connection string for MongoDB (default: `mongodb://localhost:27017/`)
- `MONGODB_DATABASE`: Database name (default: `song_recommender`)
- `MONGODB_COLLECTION`: Collection name for songs (default: `songs`)

## Usage Pipeline

### 1. Data Ingestion
Parse the HDF5 dataset and upsert the records into MongoDB:
```bash
python -m src.data_handling.ingest --path data/
```

### 2. Validation
Verify the MongoDB contents, checking connectivity, document counts, required metadata, and indexes:
```bash
python -m src.database.validate_db
```

### 3. Running the Recommender
The DBSCAN CLI reads the songs collection from MongoDB through the Spark connector and returns up to 10 recommendations for the given song title and artist. Parquet export is not required for DBSCAN:
```bash
python -m src.main --title "Song Title" --artist "Artist Name"
```

Tune DBSCAN with `--eps`, `--min-samples`, and `--recommendations` as needed.
The default radius is `3.0` when the catalog has usable timbre features and
`0.5` for scalar-only data. Tune again for other catalogs.

To capture fit time, repeated query latency, and Recall@10 against an exact
full-catalog scan, run the DBSCAN benchmark. It fits once, warms the query path,
then measures 20 deterministic seed songs by default. The JSON report is saved
to `results/dbscan_benchmark.json`:

```bash
docker compose run --rm app python -m src.spark.dbscan_benchmark --queries 20
```

Spark KNN jobs save the fitted pipeline under `models/knn_spark`. Add
`--load-model` to a `recommend`, `evaluate`, or `precompute` command to reuse
that pipeline and skip training. The job still reads and indexes the Parquet
catalog for recommendations:

```bash
docker compose run --rm app python -m src.spark.knn_job recommend --load-model --title "Song Title" --artist "Artist"
```

*(Alternatively, you can run `./start.sh` to see a quick overview of the available project commands).*

## Streamlit UI

After installing `requirements.txt`, run this from the repository root on Linux
or macOS. For native Windows, use the PowerShell setup below.

```bash
python -m streamlit run src/streamlit_app.py
```

On first load, the app checks MongoDB for songs. If the catalog is empty, it
imports the Million Song Dataset from `data/`. Place extracted `.h5` files or a
`.tar.gz`, `.tgz`, or `.tar` archive there. If startup fails, fix the connection
or dataset and click **Retry**.

Enter a song title and artist, choose an algorithm, and submit to see ranked
recommendations. KNN is selected by default. The UI trains each selected
algorithm on the MongoDB catalog the first time you use it and reuses the
fitted model until Streamlit restarts. The first search takes longer,
especially for DBSCAN.
The UI uses Spark and Java and reads from MongoDB directly.

On native Windows, Spark also needs the [Hadoop Windows tools](https://github.com/dotnet/spark/blob/main/docs/building/windows-instructions.md#pre-requisites).
The commands below assume the tools are installed in `.venv/hadoop-windows/bin`
and `java.exe` is on `PATH`. Run them in the PowerShell session where you start
Streamlit. If the Hadoop tools are installed elsewhere, point `HADOOP_HOME` to
the directory containing their `bin` folder.

```powershell
$env:JAVA_HOME = Split-Path -Parent (Split-Path -Parent (Get-Command java.exe).Source)
$env:HADOOP_HOME = (Resolve-Path .\.venv\hadoop-windows).Path
$env:PATH = "$env:HADOOP_HOME\bin;$env:PATH"
$env:SPARK_LOCAL_IP = '127.0.0.1'
$env:SPARK_MASTER = 'local[4]'
$env:SPARK_SHUFFLE_PARTITIONS = '8'
$env:PYSPARK_PYTHON = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $env:PYSPARK_PYTHON -m streamlit run src/streamlit_app.py
```

Docker Compose uses the Linux app image with Java already installed. The app
uses the Compose MongoDB volume and can import from the mounted `data/`
directory when that volume is empty.

```bash
docker compose build app
docker compose run --rm -p 127.0.0.1:8501:8501 app python -m streamlit run src/streamlit_app.py --server.address 0.0.0.0
```

## Recommender Models
We implement four different machine learning approaches to compare recommendation quality:
- **KNN (K-Nearest Neighbors):** Finds the closest songs in the feature space using cosine similarity.
- **DBSCAN:** Identifies density-connected clusters of songs.
- **GMM (Gaussian Mixture Model):** Assigns songs to probabilistic Gaussian components.
- **Hierarchical Clustering:** Uses bisecting k-means to split songs into clusters, then ranks tracks in the seed's cluster by Euclidean distance on standardized features.

## Data Preparation & Schema
- **Reduction:** Selects identity fields, year/release, and a compact set of useful numeric analysis features from the HDF5 dataset.
- **Cleansing:** Skips unreadable HDF5 files and records without title or artist; decodes byte strings; normalizes whitespace/case for lookup; converts non-finite numbers to null.
- **Transformation:** Extracts scalar values and summarizes each of the 12 segment timbre coefficients with a mean and population standard deviation.
- **Storage:** Uses one MongoDB document per song and bulk upserts to support repeatable ingestion.

### MongoDB Document Schema
Each song document in MongoDB is structured with the following key fields:
- `song_id`: string (Unique identifier for the song)
- `track_id`: string (Unique identifier for the specific track version)
- `title`: string (Song title)
- `artist`: string (Artist name)
- `title_normalized`: string (Lowercase, whitespace-stripped title for searches)
- `artist_normalized`: string (Lowercase, whitespace-stripped artist for searches)
- `release`: string (Album release name)
- `artist_id`: string (Unique identifier for the artist)
- `duration`, `tempo`, `loudness`: float (Audio features)
- `timbre_mean_01` through `timbre_mean_12` and `timbre_std_01` through `timbre_std_12`: floats (Track-level summaries of segment timbre, when available)
- `key`, `mode`, `time_signature`: float (Musical features)
- `key_confidence`, `mode_confidence`, `time_signature_confidence`: float
- `artist_familiarity`, `artist_hotness`, `song_hotness`: float (Popularity metrics)
- `year`: float (Release year)

## Credit
```text
Thierry Bertin-Mahieux, Daniel P.W. Ellis, Brian Whitman, and Paul Lamere. 
The Million Song Dataset. In Proceedings of the 12th International Society
for Music Information Retrieval Conference (ISMIR 2011), 2011.
```
