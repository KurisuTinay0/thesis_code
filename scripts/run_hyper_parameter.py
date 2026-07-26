"""Search SF-SIR hyperparameters and generate rolling forecasts."""
import sys
import numpy as np
import pandas as pd
import warnings
from pathlib import Path
from scipy.stats.mstats import winsorize
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

# Make modules in ../src importable when this script is run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sf_sir import sf_sir

warnings.filterwarnings('ignore')

# standardize date column
def standardize_date_column(df):
    df = df.copy()
    date_col = df.columns[0]

    # rename the first column to 'date' if it's not already named 'date'
    if date_col != 'date':
        df = df.rename(columns={date_col: 'date'})

    # parse the date column to datetime, handling various formats and missing values
    def parse_date(x):
        # if x is NaN, return NaT
        if pd.isna(x):
            return pd.NaT

        # if x is a number, convert to string
        if isinstance(x, (int, float, np.integer, np.floating)):
            x = str(int(x))

        x_str = str(x)

        # Try multiple date formats
        date_formats = ['%Y-%m-%d', '%Y/%m/%d', '%Y.%m.%d', '%Y%m%d']
        for fmt in date_formats:
            try:
                return pd.to_datetime(x_str, format=fmt)
            except:
                continue

        return pd.to_datetime(x_str)

    # apply the parsing function to the 'date' column
    df['date'] = df['date'].apply(parse_date)
    df = df.dropna(subset=['date']).reset_index(drop=True)

    return df


# process a single country's data
def process_country_worker(args):
    # parameters
    country_code, actual_path, factor_path, save_dir, nslices = args

    actual_path = Path(actual_path)
    factor_path = Path(factor_path)
    save_dir = Path(save_dir)

    # check if the files exist
    try:
        if not actual_path.exists() or not factor_path.exists():
            return f"Error:{country_code}: data missing"

        # data loading
        actual_df = standardize_date_column(pd.read_csv(actual_path))
        factor_df = standardize_date_column(pd.read_csv(factor_path))

        # the first column of actual_df is the date, the second column is the actual value
        actual_value_col = [c for c in actual_df.columns if c != 'date'][0]

        # merge the two dataframes on 'date'
        merged = pd.merge(
            actual_df[['date', actual_value_col]].rename(
                columns={actual_value_col: 'actual'}
            ),
            factor_df,
            on='date',
            how='inner'
        ).sort_values('date').reset_index(drop=True)

        # parameter settings
        T = len(merged)
        val_start, val_end = 60, 90

        if T < val_end + 30:
            return f"Error:{country_code}: insufficient data"

        # prepare data for modeling
        # extract dates, actual values, and factor values
        dates = merged['date'].values  # dates
        y = merged['actual'].values.astype(float)  # actual values
        X_cols = [col for col in merged.columns if col not in ['date', 'actual']]  # factor columns
        X = merged[X_cols].values.astype(float)  # factor values

        # winsorize
        y = winsorize(y, limits=[0.01, 0.01])
        for i in range(X.shape[0]):
            X[i, :] = winsorize(X[i, :], limits=[0.01, 0.01])

        # standardize
        row_mu = np.nanmean(X, axis=1, keepdims=True)
        row_sigma = np.nanstd(X, axis=1, keepdims=True)
        row_sigma[row_sigma == 0] = 1.0
        X = (X - row_mu) / row_sigma
        X = np.nan_to_num(X, nan=0.0)

        # hyperparameter search
        best_mse = float('inf')
        best_K, best_L = 1, 1
        max_K_search = min(5, X.shape[1])

        for K_val in range(1, max_K_search + 1):
            # search for L_val, the range (1-2) can be adjusted as needed
            for L_val in range(1, 3):
                if L_val > K_val or L_val >= nslices:
                    continue

                temp_val_errors = []

                # search for the best hyperparameters using a rolling window approach
                for t in range(val_start, val_end):
                    X_train, y_train = X[0:t], y[1:t+1]
                    X_new, target = X[t:t+1], y[t+1]

                    # column standardization
                    mu = np.mean(X_train, axis=0)
                    sigma = np.std(X_train, axis=0)
                    sigma[sigma == 0] = 1.0

                    X_tr_std = (X_train - mu) / sigma
                    X_nw_std = (X_new - mu) / sigma

                    try:
                        yhat = sf_sir(
                            y=y_train,
                            X=X_tr_std.T,
                            newX=X_nw_std.T,
                            type="LM",
                            K=K_val,
                            L=L_val,
                            discretization=True,
                            nslices=nslices
                        )
                        val_pred = yhat[0] if isinstance(yhat, np.ndarray) else yhat

                        temp_val_errors.append(float((val_pred - target) ** 2))
                    except:
                        temp_val_errors.append(99999999)

                # if no valid predictions were made, skip to the next hyperparameter combination
                if not temp_val_errors:
                    continue

                current_mse = np.mean(temp_val_errors)

                # update best hyperparameters if current MSE is lower
                if current_mse < best_mse:
                    best_mse = current_mse
                    best_K = K_val
                    best_L = L_val

        # out of sample prediction using the best hyperparameters
        oos_results = []

        # rolling window prediction
        for t in range(val_end, T-1):
            # testing data set and standardization
            X_train, y_train = X[0:t], y[1:t+1]
            X_new, target = X[t:t+1], y[t+1]

            mu = np.mean(X_train, axis=0)
            sigma = np.std(X_train, axis=0)
            sigma[sigma == 0] = 1.0

            X_tr_std = (X_train - mu) / sigma
            X_nw_std = (X_new - mu) / sigma

            # prediction using the best hyperparameters
            yhat = sf_sir(
                y=y_train,
                X=X_tr_std.T,
                newX=X_nw_std.T,
                type="LM",
                K=best_K,
                L=best_L,
                discretization=True,
                nslices=nslices
            )
            oos_pred = yhat[0] if isinstance(yhat, np.ndarray) else yhat

            oos_results.append({
                'date': dates[t+1],
                'actual': float(target),
                'prediction': oos_pred
            })

        # data saving
        # create the save directory if it doesn't exist
        save_dir.mkdir(parents=True, exist_ok=True)

        pd.DataFrame(oos_results).to_excel(save_dir / "predictions.xlsx", index=False,engine="openpyxl")

        pd.DataFrame([{
            'country': country_code,
            'best_K': best_K,
            'best_L': best_L,
            'nslices': nslices,
            'mse': best_mse
        }]).to_excel(save_dir / "optimal_params.xlsx",index=False,engine="openpyxl")

        return (f"complete {country_code}: optimal K={best_K}, L={best_L}")

    except Exception as e:
        return f"Error:{country_code}: {str(e)}"

# main
def main():
    # project folders
    root_data_dir = PROJECT_ROOT / "data" / "raw"

    # forecast configuration
    return_type = "longshort"
    nslices = 10

    # output directory
    output_root = PROJECT_ROOT/ "results"/ "forecasts"/ "hyper_para"

    if not root_data_dir.exists():
        raise FileNotFoundError(f"Data folder not found: {root_data_dir}")

    country_dirs = [d.name for d in root_data_dir.iterdir() if d.is_dir()]

    # multiprocessing setup
    tasks = []

    for country_code in country_dirs:
        c_path = root_data_dir / country_code

        f_file = c_path/ f"{country_code}_factor_return_{return_type}.csv"
        
        a_file = c_path / f"{country_code}_mkt_exc_ret.csv"
        save_dir = output_root / country_code

        tasks.append((
            country_code,
            a_file,
            f_file,
            save_dir,
            nslices
        ))

    if not tasks:
        print(f"No country folders found under: {root_data_dir}")
        return

    num_workers = min(16, cpu_count(), len(tasks))

    print(f"Starting parallel computation... Cores: {num_workers} | Total Countries: {len(tasks)}")

    # using pool and tqdm for progress tracking
    with Pool(processes=num_workers) as pool:
        for result in tqdm(
            pool.imap_unordered(process_country_worker, tasks),
            total=len(tasks),
            desc="Total Progress",
            unit="Country"
        ):
            tqdm.write(f">>> {result}")


if __name__ == "__main__":
    main()