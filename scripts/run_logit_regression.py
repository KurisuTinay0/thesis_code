"""Run JF rolling forecasts using Enet, Combine, Cenet, Avg, PC, and PLS."""

import warnings
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats.mstats import winsorize
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

warnings.filterwarnings("ignore")

# Project paths and forecast settings
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "raw"

RETURN_TYPE = "short"
OUTPUT_ROOT = PROJECT_ROOT / "results" / "forecasts" / "jf" / RETURN_TYPE

R_INITIAL = 60
P_HOLD = 30
MIN_T = 120
MAX_PROCESSES = 16

def estimate_enet_aicc_python(X, y, lower_limit=None):
    """Estimate Elastic Net coefficients using AICc for lambda selection."""

    n_samples, n_features = X.shape

    if n_samples <= 10:
        return {"b": np.zeros(n_features + 1)}

    scaler_x = StandardScaler()

    try:
        X_scaled = scaler_x.fit_transform(X)
    except Exception:
        return {"b": np.zeros(n_features + 1)}

    y_mean = np.mean(y)
    y_centered = y - y_mean
    alpha_param = 0.5

    xy = X_scaled.T @ y_centered
    lambda_max = np.max(np.abs(xy)) / (n_samples * alpha_param + 1e-9)

    lambdas = np.exp(
        np.linspace(
            np.log(lambda_max + 1e-9),
            np.log(lambda_max * 1e-4 + 1e-9),
            30
        )
    )

    best_aicc = np.inf
    best_model = None

    for lmd in lambdas:
        model = ElasticNet(
            alpha=lmd,
            l1_ratio=0.5,
            positive=(lower_limit == 0),
            max_iter=5000,
            tol=1e-4
        )

        try:
            model.fit(X_scaled, y_centered)
        except Exception:
            continue

        y_pred = model.predict(X_scaled)
        rss = np.sum((y_centered - y_pred) ** 2)
        k = np.sum(np.abs(model.coef_) > 1e-8) + 1

        if n_samples > k + 1:
            aicc = (
                n_samples * np.log(rss / n_samples + 1e-10)
                + 2 * k * n_samples / (n_samples - k - 1)
            )

            if aicc < best_aicc:
                best_aicc = aicc
                best_model = model

    if best_model is None:
        return {"b": np.zeros(n_features + 1)}

    beta_scaled = best_model.coef_
    beta_original = beta_scaled / (scaler_x.scale_ + 1e-10)
    intercept = y_mean - scaler_x.mean_ @ beta_original

    return {"b": np.concatenate(([intercept], beta_original))}

def fill_row_missing_values(X):
    """Fill missing factor values with each row's mean."""

    X = X.copy()

    for row_index in range(X.shape[0]):
        missing_mask = np.isnan(X[row_index])

        if missing_mask.any():
            row_mean = np.nanmean(X[row_index])
            X[row_index, missing_mask] = row_mean if not np.isnan(row_mean) else 0.0

    return X

def process_country_jf(args):
    """Run all JF forecasting methods for one country."""

    country_code, data_root, output_root = args

    country_dir = Path(data_root) / country_code
    out_dir = Path(output_root) / country_code

    factor_file = country_dir / f"{country_code}_factor_return_{RETURN_TYPE}.csv"
    actual_file = country_dir / f"{country_code}_mkt_exc_ret.csv"

    try:
        if not factor_file.exists():
            return f"Skip {country_code}: factor file missing: {factor_file}"

        if not actual_file.exists():
            return f"Skip {country_code}: actual return file missing: {actual_file}"

        out_dir.mkdir(parents=True, exist_ok=True)

        # Load actual market returns and anomaly portfolio returns
        df_ret = pd.read_csv(actual_file)
        df_ano = pd.read_csv(factor_file)

        df_ret.rename(columns={df_ret.columns[0]: "date"}, inplace=True)
        df_ano.rename(columns={df_ano.columns[0]: "date"}, inplace=True)

        df_ret["date"] = pd.to_datetime(df_ret["date"].astype(str), errors="coerce")
        df_ano["date"] = pd.to_datetime(df_ano["date"].astype(str), errors="coerce")

        df_ret = df_ret.dropna(subset=["date"])
        df_ano = df_ano.dropna(subset=["date"])

        actual_columns = [column for column in df_ret.columns if column != "date"]

        if not actual_columns:
            return f"Error {country_code}: no actual return column found"

        actual_column = actual_columns[0]

        # Merge actual returns and factor returns by date
        merged = (
            pd.merge(df_ret[["date", actual_column]], df_ano, on="date", how="inner")
            .sort_values("date")
            .reset_index(drop=True)
        )

        T = len(merged)

        if T < MIN_T:
            return f"Error {country_code}: insufficient data length {T} < {MIN_T}"

        date_series = merged["date"]

        y_values = np.asarray(
            winsorize(
                merged[actual_column].to_numpy(dtype=float),
                limits=[0.01, 0.01]
            ),
            dtype=float
        )

        X_raw = merged.drop(columns=["date", actual_column]).to_numpy(dtype=float)
        X_raw = fill_row_missing_values(X_raw)

        methods = ["Enet", "Combine", "Cenet", "Avg", "Pc", "Pls"]

        p_forecast = T - R_INITIAL
        forecast_all = pd.DataFrame(np.nan, index=range(p_forecast), columns=methods)
        forecast_uni = np.full((p_forecast, X_raw.shape[1]), np.nan)

        # Rolling expanding-window forecasts
        for s in range(1, p_forecast + 1):
            current_index = R_INITIAL + s - 1

            y_train = y_values[1:current_index]
            X_train_full = X_raw[: current_index - 1]
            x_new_raw = X_raw[current_index - 1]

            # Univariate forecasts
            for factor_index in range(X_raw.shape[1]):
                try:
                    x_train_single = X_train_full[:, factor_index]

                    if np.std(x_train_single) > 1e-10:
                        model_uni = sm.OLS(
                            y_train,
                            sm.add_constant(x_train_single)
                        ).fit()

                        forecast_uni[s - 1, factor_index] = model_uni.predict(
                            [1, x_new_raw[factor_index]]
                        )[0]

                except Exception:
                    continue

            # Remove factors that are constant in the current training sample
            std_mask = np.nanstd(X_train_full, axis=0) > 1e-10
            X_train_effective = X_train_full[:, std_mask]
            x_new_effective = np.insert(x_new_raw[std_mask], 0, 1.0)

            # Elastic Net forecast
            if X_train_effective.shape[1] > 0:
                enet_result = estimate_enet_aicc_python(
                    X_train_effective,
                    y_train
                )

                forecast_all.at[s - 1, "Enet"] = (
                    enet_result["b"] @ x_new_effective
                )

            # Simple combination of univariate forecasts
            forecast_all.at[s - 1, "Combine"] = np.nanmean(
                forecast_uni[s - 1]
            )

            # Average-factor forecast
            try:
                average_factor = np.nanmean(
                    X_raw[:current_index],
                    axis=1
                )

                model_avg = sm.OLS(
                    y_values[1:current_index],
                    sm.add_constant(average_factor[:-1])
                ).fit()

                forecast_all.at[s - 1, "Avg"] = model_avg.predict(
                    [1, average_factor[-1]]
                )[0]

            except Exception:
                pass

            # Combined Elastic Net forecast
            y_combination = y_values[R_INITIAL:current_index]
            X_combination_full = forecast_uni[: len(y_combination)]
            valid_columns = ~np.any(np.isnan(X_combination_full), axis=0)

            if valid_columns.sum() > 0 and len(y_combination) > 12:
                X_combination = X_combination_full[:, valid_columns]

                cenet_result = estimate_enet_aicc_python(
                    X_combination,
                    y_combination,
                    lower_limit=0
                )

                selected_columns = np.where(
                    cenet_result["b"][1:] > 1e-8
                )[0]

                if len(selected_columns) >= 1:
                    original_indices = np.where(valid_columns)[0][selected_columns]

                    forecast_all.at[s - 1, "Cenet"] = np.nanmean(
                        forecast_uni[s - 1, original_indices]
                    )

                else:
                    forecast_all.at[s - 1, "Cenet"] = np.nanmean(
                        forecast_uni[s - 1, valid_columns]
                    )

            if np.isnan(forecast_all.at[s - 1, "Cenet"]):
                forecast_all.at[s - 1, "Cenet"] = np.mean(y_train)

            # Principal-component and PLS forecasts
            try:
                scaler = StandardScaler()

                X_standardized = scaler.fit_transform(
                    np.vstack([X_train_full, x_new_raw])
                )

                _, _, vt = np.linalg.svd(
                    X_standardized[:-1],
                    full_matrices=False
                )

                first_pc_train = X_standardized[:-1] @ vt[0]
                first_pc_new = X_standardized[-1] @ vt[0]

                model_pc = sm.OLS(
                    y_train,
                    sm.add_constant(first_pc_train)
                ).fit()

                forecast_all.at[s - 1, "Pc"] = model_pc.predict(
                    [1, first_pc_new]
                )[0]

                pls = PLSRegression(n_components=1, scale=False)
                pls.fit(X_standardized[:-1], y_train)

                forecast_all.at[s - 1, "Pls"] = pls.predict(
                    X_standardized[-1].reshape(1, -1)
                ).item()

            except Exception:
                pass

        # Remove the 30-period holdout section
        final_df = forecast_all.iloc[P_HOLD:].reset_index(drop=True)
        evaluation_dates = date_series.iloc[R_INITIAL + P_HOLD:]

        final_df.insert(
            0,
            "date",
            evaluation_dates.dt.strftime("%Y-%m-%d").to_numpy()
        )

        out_file = out_dir / f"{country_code}_JF_forecast.xlsx"
        final_df.to_excel(out_file, index=False, engine="openpyxl")

        return (
            f"Done {country_code}: {len(final_df)} forecast periods; "
            f"saved to {out_file}"
        )

    except Exception as error:
        return f"Error {country_code}: {error}"

def main():
    """Run JF forecasts for every country folder."""

    if not DATA_ROOT.exists():
        raise FileNotFoundError(f"Data folder not found: {DATA_ROOT}")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    countries = sorted(
        directory.name
        for directory in DATA_ROOT.iterdir()
        if directory.is_dir()
    )

    if not countries:
        print(f"No country folders found under: {DATA_ROOT}")
        return

    tasks = [
        (country, DATA_ROOT, OUTPUT_ROOT)
        for country in countries
    ]

    num_processes = min(
        MAX_PROCESSES,
        cpu_count(),
        len(tasks)
    )

    print(
        f"JF rolling forecast "
        f"(return type={RETURN_TYPE}, R={R_INITIAL}, "
        f"Phold={P_HOLD}, MinT={MIN_T})"
    )

    print(f"Input root: {DATA_ROOT}")
    print(f"Output root: {OUTPUT_ROOT}")
    print(f"Countries: {len(countries)}")
    print(f"Processes: {num_processes}")

    with Pool(processes=num_processes) as pool:
        results = pool.imap_unordered(
            process_country_jf,
            tasks
        )

        for result in tqdm(
            results,
            total=len(tasks),
            desc="JF progress"
        ):
            tqdm.write(f">>> {result}")

if __name__ == "__main__":
    main()