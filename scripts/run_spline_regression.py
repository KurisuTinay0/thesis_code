"""Run spline regression forecasts for long, short, and long-short factors."""

import os
import warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from tqdm import tqdm

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Raw data directory:
# thesis_code/data/raw/ARE/
DATA_ROOT = PROJECT_ROOT / "data" / "raw"

# Forecast output root:
# thesis_code/results/forecasts/spline/
SAVE_ROOT = PROJECT_ROOT / "results" / "forecasts" / "spline"

# Standardize the date column
def standardize_date_column(df):
    df = df.copy()
    date_col = df.columns[0]

    if date_col != "date":
        df = df.rename(columns={date_col: "date"})

    def parse_date(x):
        if pd.isna(x):
            return pd.NaT

        if isinstance(x, (int, float, np.integer, np.floating)):
            x = str(int(x))

        x_str = str(x)

        date_formats = [
            "%Y-%m-%d",
            "%Y/%m/%d",
            "%Y.%m.%d",
            "%Y%m%d"
        ]

        for fmt in date_formats:
            try:
                return pd.to_datetime(x_str, format=fmt)
            except Exception:
                continue

        return pd.to_datetime(x_str)

    df["date"] = df["date"].apply(parse_date)
    df = df.dropna(subset=["date"]).reset_index(drop=True)

    return df

# Run one spline forecasting task
def run_single_task(args):
    country_code, actual_path, factor_path, save_dir, degree, n_knots, ret_type = args

    start_window = 60
    min_required_len = start_window + 30

    try:
        if not os.path.exists(actual_path):
            return (
                f"Skip {country_code} ({ret_type}): "
                f"market return file missing: {actual_path}"
            )

        if not os.path.exists(factor_path):
            return (
                f"Skip {country_code} ({ret_type}): "
                f"factor file missing: {factor_path}"
            )

        actual_df = standardize_date_column(pd.read_csv(actual_path))
        factor_df = standardize_date_column(pd.read_csv(factor_path))

        actual_value_col = [
            column for column in actual_df.columns
            if column != "date"
        ][0]

        merged = pd.merge(
            actual_df[["date", actual_value_col]].rename(
                columns={actual_value_col: "actual"}
            ),
            factor_df,
            on="date",
            how="inner"
        )

        merged = merged.sort_values("date").reset_index(drop=True)
        total_length = len(merged)

        if total_length < min_required_len:
            return (
                f"Skip {country_code} ({ret_type}): "
                f"Data len {total_length} < {min_required_len}"
            )

        dates = merged["date"].values
        y = merged["actual"].values.astype(float)

        x_columns = [
            column for column in merged.columns
            if column not in ["date", "actual"]
        ]

        # Remove factor columns that are entirely zero
        valid_x_columns = [
            column for column in x_columns
            if not (merged[column].fillna(0) == 0).all()
        ]

        if len(valid_x_columns) == 0:
            return (
                f"Skip {country_code} ({ret_type}): "
                "All factor columns are entirely zero"
            )

        x = merged[valid_x_columns].values.astype(float)

        # Fill missing values with the mean of non-missing factors in the same row
        for t in range(x.shape[0]):
            if np.isnan(x[t, :]).any():
                row_mean = np.nanmean(x[t, :])
                x[t, np.isnan(x[t, :])] = row_mean if not np.isnan(row_mean) else 0

        all_results = []

        # Forecasting pipeline:
        # 1. Standardization
        # 2. PCA dimension reduction
        # 3. Spline expansion
        # 4. Linear regression
        spline_pipeline = make_pipeline(
            StandardScaler(),
            PCA(n_components=3),
            SplineTransformer(
                n_knots=n_knots,
                degree=degree,
                include_bias=False
            ),
            LinearRegression()
        )

        # Rolling forecasts
        for t in range(start_window, total_length - 1):
            x_train_raw = x[0:t]
            y_train = y[1:t + 1]

            x_new_raw = x[t:t + 1]
            actual_target = y[t + 1]

            spline_forecast = {
                "date": dates[t + 1],
                "actual": actual_target
            }

            try:
                spline_pipeline.fit(x_train_raw, y_train)
                y_hat = spline_pipeline.predict(x_new_raw)[0]
                spline_forecast["forecast"] = y_hat

            except Exception as spline_error:
                if t == start_window:
                    tqdm.write(
                        f"[{country_code} - {ret_type}] "
                        f"Spline error at t={t}: {spline_error}"
                    )

                spline_forecast["forecast"] = np.nan

            all_results.append(spline_forecast)

        if all_results:
            results_df = pd.DataFrame(all_results)

            # Output file example:
            # ARE_spline_forecast_long.csv
            file_name = f"{country_code}_spline_forecast_{ret_type}.csv"
            output_file = Path(save_dir) / file_name

            results_df.to_csv(output_file, index=False)

            return f"Success {country_code} ({ret_type}): {output_file}"

        return (
            f"Skip {country_code} ({ret_type}): "
            "No forecast results generated"
        )

    except Exception as error:
        return f"Error {country_code} ({ret_type}): {str(error)}"

def main():
    # Path configuration
    data_root = DATA_ROOT
    save_root = SAVE_ROOT

    print("\nProject paths:")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Raw data directory: {data_root}")
    print(f"Forecast output directory: {save_root}")

    if not data_root.exists():
        raise FileNotFoundError(f"Raw data directory not found: {data_root}")

    # Spline regression parameters
    degree_values = [3]
    n_knots_values = [3]

    # Three factor portfolio types
    ret_types = ["long", "short", "longshort"]

    # Get all country directories
    country_dirs = sorted(
        directory.name
        for directory in data_root.iterdir()
        if directory.is_dir()
    )

    if not country_dirs:
        print(f"No country folders found under: {data_root}")
        return

    tasks = []

    for country in country_dirs:
        # Market excess return file:
        # data/raw/ARE/ARE_mkt_exc_ret.csv
        mkt_ret_file = data_root / country / f"{country}_mkt_exc_ret.csv"

        for ret_type in ret_types:
            # factor files:
            factor_file = (
                data_root
                / country
                / f"{country}_monthly_factor_return_{ret_type}.csv"
            )

            # Save by factor type and country:
            # results/forecasts/spline/long/ARE/
            # results/forecasts/spline/short/ARE/
            # results/forecasts/spline/longshort/ARE/
            save_dir = save_root / ret_type / country
            save_dir.mkdir(parents=True, exist_ok=True)

            for degree in degree_values:
                for n_knots in n_knots_values:
                    tasks.append(
                        (
                            country,
                            mkt_ret_file,
                            factor_file,
                            save_dir,
                            degree,
                            n_knots,
                            ret_type
                        )
                    )

    num_processes = min(12, len(tasks))

    print(
        f"\nStarting parallel computation with {num_processes} processes "
        f"for {len(tasks)} spline regression tasks."
    )

    results = []

    with Pool(processes=num_processes) as pool:
        task_results = pool.imap_unordered(run_single_task, tasks)

        for result in tqdm(
            task_results,
            total=len(tasks),
            desc="Spline-Reg"
        ):
            results.append(result)
            tqdm.write(f">>> {result}")

    success_count = sum(
        1 for result in results
        if result.startswith("Success")
    )

    print("\n=== Execution Status Report ===")
    print(f"Successful tasks: {success_count} / {len(results)}")

    for result in results:
        if not result.startswith("Success"):
            print(result)

if __name__ == "__main__":
    main()