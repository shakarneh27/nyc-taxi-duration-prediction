# NYC Yellow Taxi Trip Duration Prediction

Big Data course project comparing simple and multiple linear regression for predicting taxi trip duration using Apache Spark and NYC TLC Yellow Taxi records from January 2025.

## Research question

How much do passenger, spatial, and temporal features improve prediction relative to a distance-only linear regression model on a chronological holdout?

## Dataset

- Source: [NYC Taxi & Limousine Commission (TLC) Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
- File: [January 2025 Yellow Taxi Parquet](https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-01.parquet).
- Raw records: 3,475,226 (20 columns).
- Retained records after preprocessing: 2,809,483.
- Target: trip duration in minutes, calculated from pickup and drop-off timestamps.
- Expected SHA-256: `9af277e4c0d3f9deb30644da822981e1e7df6af58313170fd3aa8a474485488a`.

The dataset is downloaded from its official source by the notebook and is not stored in this repository.

## Methodology

1. Ingest Parquet data with PySpark.
2. Select required fields, remove null and duplicate records, and apply fixed validity filters.
3. Derive pickup hour, weekday, and trip duration.
4. Split records chronologically using pickup dates: January 1–24 for training (2,147,262 trips), January 25–31 for testing (662,221 trips).
5. Fit two Spark MLlib pipelines on training data only.
   - **Simple LR:** trip distance.
   - **Multiple LR:** distance, passenger count, pickup and drop-off zone IDs, pickup hour, and weekday. Categorical values are indexed and one-hot encoded.
6. Evaluate both models on the same held-out trips.

## Results

These are the saved outputs in the project notebook (not a new training run).

| Test metric | Simple LR | Multiple LR |
| --- | ---: | ---: |
| MAE (min) | 4.5608 | 3.9409 |
| RMSE (min) | 6.9773 | 6.0811 |
| MSE (min²) | 48.6828 | 36.9793 |
| R² | 0.6480 | 0.7326 |
| MAPE (%) | 44.2066 | 36.6946 |
| Within 5 minutes (%) | 70.0970 | 75.7546 |
| P90 absolute error (min) | 9.2575 | 8.0816 |

The multiple regression model reduced test MAE by **13.59%** relative to the distance-only model.

## Run the project

### Google Colab (recommended)

1. Open [Google Colab](https://colab.research.google.com/).
2. Choose **File > Open notebook > GitHub**, and select this repository's `Taxi_Course_(2).ipynb`.
3. Run all cells in order. The first cell installs the dependencies, and the notebook downloads the January 2025 dataset if it is not already present.
4. Inspect model evaluation tables and charts. The run produces `Simple_results.csv`, `LR_results.csv`, and `Course_metrics.csv`.

The notebook uses PySpark 3.5.5 in local mode (`local[2]`), with 3 GB driver memory and 16 shuffle partitions. Runtime and memory needs may vary.

## Repository files

- `Taxi_Course_(2).ipynb`: original course notebook with saved outputs.
- `Course_metrics.csv`: rounded saved training and test metrics extracted from the notebook.
- `requirements.txt`: Python dependencies used by the notebook.

## Interactive prediction dashboard

Open `index.html` in a browser. The entire dashboard runs offline after download, with no server or Python runtime required. Choose trip distance, passenger count, pickup and drop-off zone IDs, pickup hour and weekday, then predict both models.

The browser model is an independently refitted ordinary least-squares model using pandas/SciPy, the same data fingerprint, feature definitions, cleaning rules and chronological split as the PySpark notebook. Its coefficients and held-out validation results are saved in `web_model.json`. The original Spark metrics remain in `Course_metrics.csv`; they are not replaced by the local fit.

To rebuild the dashboard after retraining (requires Python packages `pandas`, `numpy`, `pyarrow`, and `scipy`):

```bash
python train_web_model.py /path/to/yellow_tripdata_2025-01.parquet
python build_dashboard.py
```

`dashboard_template.html` is the editable web interface template. `build_dashboard.py` embeds the real trained model as JSON into the standalone `index.html`. Zone IDs refer to the NYC TLC taxi-zone identifiers present in the training records. Estimates based on an anticipated route length are demonstrations only, not validated pre-trip ETAs.

## Limitations

Only January 2025 trips passing the fixed validity filters are evaluated. Actual recorded distance is available after a trip; a pre-trip ETA system would require estimated route distance and additional validation. The project does not benchmark cluster scalability, throughput, or execution time.

## References

1. [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
2. [Spark 3.5.5 MLlib: Features](https://spark.apache.org/docs/3.5.5/ml-features.html).
3. [Spark 3.5.5 MLlib: Classification and Regression](https://spark.apache.org/docs/3.5.5/ml-classification-regression.html).
