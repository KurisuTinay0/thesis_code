"""Combine JF forecasts using rolling regression models."""
# using 6 predictors: Enet, Combine, Cenet, Avg, Pc, Pls, and 4 models: OLS, ENet, Lasso, Ridge
import warnings
from multiprocessing import Pool, cpu_count
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, RidgeCV
from tqdm import tqdm

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def calculate_r2_decimal(prediction_list, pm_df, actual_df):
    """Calculate out-of-sample R-squared relative to the PM benchmark."""
    if not prediction_list:
        return {}

    # Dataframe
    pred_df = pd.DataFrame(prediction_list)

    # standardize date columns
    pred_df["date"] = pd.to_datetime(pred_df["date"])
    pm_df = pm_df.copy()
    actual_df = actual_df.copy()
    pm_df["date"] = pd.to_datetime(pm_df["date"])
    actual_df["date"] = pd.to_datetime(actual_df["date"])

    # merge dataframes on date
    eval_df = pred_df.merge(
        actual_df[["date", "actual"]],
        on="date",
        how="inner",
    )
    eval_df = eval_df.merge(
        pm_df[["date", "pm_forecast"]],
        on="date",
        how="inner",
    )
    eval_df = eval_df.dropna()

    if eval_df.empty:
        return {}

    ss_bench = np.sum((eval_df["actual"] - eval_df["pm_forecast"]) ** 2)

    if ss_bench == 0:
        return {}

    results = {}

    # 4 models: OLS, ENet, Lasso, Ridge
    for model in ["OLS", "ENet", "Lasso", "Ridge"]:
        ss_model = np.sum((eval_df[model] - eval_df["actual"]) ** 2)
        results[model] = 1 - (ss_model / ss_bench)

    return results

# run single time
def process_single_country(task):
    (
        country_code,
        data_root,
        jf_root,
        output_root,
    ) = task

    # path
    country_data_dir = data_root / country_code
    jf_country_dir = jf_root / country_code
    country_output_dir = output_root / country_code

    forecast_file = jf_country_dir / f"{country_code}_JF_forecast.xlsx"
    pm_file = country_data_dir / f"{country_code}_forecast_pm.csv"
    actual_file = country_data_dir / f"{country_code}_mkt_exc_ret.csv"

    try:
        if not (
            forecast_file.exists()
            and pm_file.exists()
            and actual_file.exists()
        ):
            return f"Skip {country_code}: Required file missing"

        # data loading
        forecast = pd.read_excel(forecast_file)
        pm = pd.read_csv(pm_file)
        actual = pd.read_csv(actual_file)

        forecast["date"] = pd.to_datetime(forecast["date"])
        actual["date"] = pd.to_datetime(actual["date"])
        pm["date"] = pd.to_datetime(pm["date"])

        actual_val_col = actual.columns[1]
        actual["target"] = actual[actual_val_col].shift(-1)

        merged_all = pd.merge(
            forecast,
            actual[["date", "target", actual_val_col]],
            on="date",
            how="inner",
        )
        merged_all = pd.merge(
            merged_all,
            pm,
            on="date",
            how="inner",
        )

        # 6 models, without OLS
        x_cols = ["Enet", "Combine", "Cenet", "Avg", "Pc", "Pls"]
        required_cols = x_cols + ["date", "target", actual_val_col, "pm_forecast"]

        missing_cols = [
            column
            for column in required_cols
            if column not in merged_all.columns
        ]
        if missing_cols:
            return (
                f"Skip {country_code}: Missing columns "
                f"{', '.join(missing_cols)}"
            )

        merged_all = merged_all.dropna(subset=required_cols).reset_index(drop=True)

        if len(merged_all) <= 20:
            return f"Skip {country_code}: Not enough data after merging"

        prediction_list = []
        t_start = 12

        for i in range(t_start, len(merged_all) - 1):
            x_train = merged_all[x_cols].iloc[:i]
            y_train = merged_all["target"].iloc[:i]

            m_ols = LinearRegression().fit(x_train, y_train)
            m_enet = ElasticNetCV(
                l1_ratio=0.5,
                max_iter=5000,
            ).fit(x_train, y_train)
            m_lasso = LassoCV(
                max_iter=5000,
            ).fit(x_train, y_train)
            m_ridge = RidgeCV().fit(x_train, y_train)

            x_new = merged_all[x_cols].iloc[i : i + 1]
            target_date = merged_all["date"].iloc[i + 1]

            prediction_list.append(
                {
                    "date": target_date,
                    "OLS": m_ols.predict(x_new)[0],
                    "ENet": m_enet.predict(x_new)[0],
                    "Lasso": m_lasso.predict(x_new)[0],
                    "Ridge": m_ridge.predict(x_new)[0],
                }
            )

        if not prediction_list:
            return f"Skip {country_code}: No combined forecasts produced"

        pm_eval = merged_all[["date", "pm_forecast"]]
        actual_eval = merged_all[
            ["date", actual_val_col]
        ].rename(columns={actual_val_col: "actual"})

        r2_dict = calculate_r2_decimal(
            prediction_list,
            pm_eval,
            actual_eval,
        )

        country_output_dir.mkdir(parents=True, exist_ok=True)
        output_excel = (
            country_output_dir
            / f"{country_code}_mutli_combine.xlsx"
        )

        with pd.ExcelWriter(output_excel, engine="openpyxl") as writer:
            pd.DataFrame(prediction_list).to_excel(
                writer,
                sheet_name="pred",
                index=False,
            )
            pd.DataFrame([r2_dict]).to_excel(
                writer,
                sheet_name="r2_result",
                index=False,
            )

        if r2_dict:
            r2_dict["Country"] = country_code
            return r2_dict

        return f"Skip {country_code}: R2 could not be calculated"

    except Exception as error:
        return f"Error {country_code}: {error}"


def main():
    return_type = "longshort"

    data_root = PROJECT_ROOT / "data" / "raw"
    jf_root = (
        PROJECT_ROOT
        / "results"
        / "forecasts"
        / "jf"
        / return_type
    )

    # output root for combined forecasts
    output_root = jf_root

    if not data_root.exists():
        raise FileNotFoundError(f"Data folder not found: {data_root}")

    country_codes = sorted(
        directory.name
        for directory in data_root.iterdir()
        if directory.is_dir()
    )

    tasks = [
        (
            country_code,
            data_root,
            jf_root,
            output_root,
        )
        for country_code in country_codes
    ]

    if not tasks:
        print(f"No country folders found under: {data_root}")
        return

    num_processes = min(20, cpu_count(), len(tasks))
    summary_data = []

    with Pool(processes=num_processes) as pool:
        results = pool.imap_unordered(
            process_single_country,
            tasks,
        )

        for result in tqdm(
            results,
            total=len(tasks),
            desc="Combining forecasts",
        ):
            if isinstance(result, dict):
                summary_data.append(result)
            elif result:
                print(result)

    if summary_data:
        output_root.mkdir(parents=True, exist_ok=True)

        summary_df = pd.DataFrame(summary_data)
        columns = ["Country", "OLS", "ENet", "Lasso", "Ridge"]
        summary_df = summary_df[columns].sort_values("Country")

        summary_file = (
            output_root
            / f"mutli_combine_R2_summary_{return_type}.xlsx"
        )
        summary_df.to_excel(summary_file, index=False, engine="openpyxl")
        print(f"Summary saved to: {summary_file}")
    else:
        print("No valid country results were produced.")


if __name__ == "__main__":
    main()