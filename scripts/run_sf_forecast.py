"""Run SF-SIR rolling forecasts for all country folders."""

import sys
import warnings
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

# Make modules in ../src importable when this script is run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from get_k import get_k
from sf_sir import sf_sir

warnings.filterwarnings("ignore")

# standardize date format
def standardize_date_column(df):
    df = df.copy()
    date_col = df.columns[0]

    if date_col != 'date':
        df = df.rename(columns={date_col: 'date'})

    def parse_date(x):
        if pd.isna(x): return pd.NaT
        if isinstance(x, (int, float, np.integer, np.floating)):
            x = str(int(x))
        x_str = str(x)
        date_formats = ['%Y-%m-%d', '%Y/%m/%d', '%Y.%m.%d', '%Y%m%d']
        for fmt in date_formats:
            try: return pd.to_datetime(x_str, format=fmt)
            except: continue
        return pd.to_datetime(x_str)

    df['date'] = df['date'].apply(parse_date)
    df = df.dropna(subset=['date']).reset_index(drop=True)

    return df

# run a single task 
def run_single_task(country_code, actual_path, factor_path, save_dir, K_max, nslices):

    # start window and minimum required length for rolling forecast
    start_window = 60
    min_required_len = start_window + 30

    try:
        if not actual_path.exists() or not factor_path.exists():
            return f"Skip {country_code}: File missing"

        # standardize date columns
        actual_df = standardize_date_column(pd.read_csv(actual_path))
        factor_df = standardize_date_column(pd.read_csv(factor_path))

        # extract the actual value column
        actual_value_col = [column for column in actual_df.columns if column != 'date'][0]

        # merge actual and factor data on date
        merged = pd.merge(actual_df[['date', actual_value_col]].rename(columns={actual_value_col: 'actual'}),
                          factor_df, on='date', how='inner').sort_values('date').reset_index(drop=True)

        # if merged is empty or too short, skip
        T = len(merged)
        if T < min_required_len:
            return f"Skip {country_code}: Data len {T} < {min_required_len}"

        # extract dates, actual values, and factors
        dates = merged['date'].values # dates
        y = merged['actual'].values.astype(float) # actual values
        X_cols = [col for col in merged.columns if col not in ['date', 'actual']]
        X = merged[X_cols].values.astype(float) # factor values

        # fill NaN values in X with row mean
        for t in range(X.shape[0]):
            if np.isnan(X[t, :]).any():
                m = np.nanmean(X[t, :])
                X[t, np.isnan(X[t, :])] = m if not np.isnan(m) else 0

        # P:factor dimension, L: SIR dimensions, which can be adjusted
        P = X.shape[1]
        all_results = []
        L_values = [1, 2]

        # rolling forecast
        for t in range(start_window, T-1):

            X_train_raw = X[0:t] # factor values for training window
            y_train = y[1:t+1] # actual values for training window (shifted by 1)
            X_new_raw = X[t:t+1] # factor values for prediction time (t)
            actual_target = y[t+1] # actual value at prediction time (t+1)

            # standardize
            mu = np.mean(X_train_raw, axis=0)
            sigma = np.std(X_train_raw, axis=0)
            sigma[sigma == 0] = 1.0
            X_train = (X_train_raw - mu) / sigma
            X_new = (X_new_raw - mu) / sigma

            # choose K, which is the slices of SIR, can be dynamic or fixed
            if t == start_window:
                current_K = int(get_k(y_train, X_train.T, K_max))
                current_K = max(2, min(current_K, P))
            else:
                current_K = 2

            SF_Forecast = {'date': dates[t+1], 
                        'actual': actual_target, # shifted actual value for t+1
                        'K_dynamic': current_K}

            # using choosed L and K to forecast
            for L in L_values:
                if L <= current_K and L < nslices:
                    try:
                        calc_K = max(current_K, L)
                        yhat = sf_sir(y=y_train, X=X_train.T, newX=X_new.T, type="LM",
                                      K=calc_K, L=L, discretization=True, nslices=nslices)
                        SF_Forecast[f"forecast_L{L}"] = yhat[0] if isinstance(yhat, np.ndarray) else yhat
                    except Exception as e_sf:
                        if t == start_window:
                            print(f"[{country_code}] SF_SIR error L={L} at t={t}: {e_sf}")
                        SF_Forecast[f"forecast_L{L}"] = np.nan
                else:
                    SF_Forecast[f"forecast_L{L}"] = np.nan
            all_results.append(SF_Forecast)

        # save results
        if all_results:
            results_df = pd.DataFrame(all_results)
            save_dir.mkdir(parents=True, exist_ok=True)
            file_name = f"{country_code}_Kmax{K_max}_nslices{nslices}.xlsx"
            results_df.to_excel(
                save_dir / file_name,
                index=False,
                engine="openpyxl"
            )
            return f"Success {country_code}"

    except Exception as e:
        return f"Error {country_code}: {str(e)}"

def run_task(task):
    """Allow Pool.imap to call run_single_task with tuple arguments."""
    return run_single_task(*task)


def main():
    # Project folders
    data_root = PROJECT_ROOT / "data" / "raw"
    result_root = PROJECT_ROOT / "results" / "forecasts" / "sf"

    # Forecast configuration
    return_type = "short"
    K_max_values = [3]
    nslices_values = [3]

    if not data_root.exists():
        raise FileNotFoundError(f"Data folder not found: {data_root}")

    country_dirs = sorted(
        directory.name
        for directory in data_root.iterdir()
        if directory.is_dir()
    )

    tasks = []

    for country in country_dirs:
        
        country_data_dir = data_root / country
        factor_file = country_data_dir/ f"{country}_factor_return_{return_type}.csv"
        mkt_ret_file = country_data_dir / f"{country}_mkt_exc_ret.csv"
        save_dir = result_root / return_type / country

        for K_max in K_max_values:
            for nslices in nslices_values:
                tasks.append(
                    (
                        country,
                        mkt_ret_file,
                        factor_file,
                        save_dir,
                        K_max,
                        nslices,
                    )
                )

    if not tasks:
        print(f"No country folders found under: {data_root}")
        return

    num_processes = min(16, cpu_count(), len(tasks))

    with Pool(processes=num_processes) as pool:
        results = list(
            tqdm(
                pool.imap(run_task, tasks),
                total=len(tasks),
                desc="SF-SIR",
            )
        )

    for result in results:
        if not result.startswith("Success"):
            print(result)

if __name__ == "__main__":
    main()