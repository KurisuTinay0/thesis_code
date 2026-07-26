"""Run a country-level OLS regression for forecasting performance."""

import re
import traceback
from multiprocessing import Pool, cpu_count
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from tqdm import tqdm

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_PATH = PROJECT_ROOT / "data" / "raw"
EXCEL_FILE = PROJECT_ROOT / "results" / "forecasts" / "Global_JF_R2OS_CW_Summary_short.xlsx"
OUTPUT_ROOT = PROJECT_ROOT / "results" / "forecasts"

# Target column in the Clark-West summary file
TARGET_COL = "R2_OS(%)"

# Regression factor names and their corresponding raw-data columns
COL_MAP = {
    "log_dolvol": "dolvol",
    "turnover": "turnover_126d",
    "amihud": "ami_126d",
    "ivol_capm_21d": "ivol_capm_21d",
    "be_me": "be_me",
    "age": "age",
    "log_me": "me",
}

def process_single_country_dynamic(args):
    """Extract country-level regression variables without saving intermediate files."""

    country, selected_factors, base_path = args
    input_file = base_path / country / f"{country}_raw_data.csv"

    if not input_file.exists():
        print(f"Error: [{country}] input file not found: {input_file}")
        return None

    try:
        raw_cols = ["me", "date"] + [COL_MAP[factor] for factor in selected_factors]
        raw_cols = list(dict.fromkeys(raw_cols))

        # Read only the columns required for the selected regression
        df = pd.read_csv(input_file, usecols=lambda column: column in raw_cols)

        missing_columns = [column for column in raw_cols if column not in df.columns]

        if missing_columns:
            print(f"Error: [{country}] missing columns: {', '.join(missing_columns)}")
            return None

        df = df.dropna(subset=raw_cols)

        if df.empty:
            print(f"Error: [{country}] no observations remain after dropna")
            return None

        weighted_factors = [factor for factor in selected_factors if factor != "age"]

        if weighted_factors:

            def get_weighted(group):
                """Calculate one period market-cap-weighted factor values."""

                total_me = group["me"].sum()

                if total_me == 0:
                    return pd.Series({factor: np.nan for factor in weighted_factors})

                weights = group["me"] / total_me

                return pd.Series({
                    factor: (group[COL_MAP[factor]] * weights).sum()
                    for factor in weighted_factors
                })

            one_period = df.groupby("date").apply(get_weighted).reset_index()
            mean_stats = one_period.drop(columns=["date"]).mean()

        else:
            mean_stats = pd.Series(dtype=float)

        result = {"country": country}

        for factor in selected_factors:
            if factor == "age":
                result[factor] = df["age"].max()

            elif factor in ["log_dolvol", "log_me"]:
                value = mean_stats.get(factor, np.nan)
                result[factor] = np.log(value) if pd.notna(value) and value > 0 else np.nan

            else:
                result[factor] = mean_stats.get(factor, np.nan)

        return result

    except Exception as error:
        print(f"Error: [{country}]: {error}")
        return None

def parse_r2os(value):
    """Extract a numeric R-squared value from an Excel cell."""

    if pd.isna(value) or value == "":
        return np.nan

    match = re.search(r"[-+]?(?:\d*\.\d+|\d+)", str(value))
    return float(match.group(0)) if match else np.nan

def main():
    print("\nProject paths:")
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Raw data     : {BASE_PATH}")
    print(f"Summary file : {EXCEL_FILE}")
    print(f"Output root  : {OUTPUT_ROOT}")

    print("\n" + "=" * 70)
    print("Available factors:")
    print("age log_dolvol amihud log_me turnover ivol_capm_21d be_me")
    print("=" * 70)

    user_input = input("Input factors for regression: ")

    selected_factors = [factor.strip() for factor in user_input.split() if factor.strip()]
    selected_factors = list(dict.fromkeys(selected_factors))

    if not selected_factors:
        print("Error: No factors provided.")
        return

    invalid_factors = [factor for factor in selected_factors if factor not in COL_MAP]

    if invalid_factors:
        print(f"Error: Unsupported factors: {', '.join(invalid_factors)}")
        return

    if not BASE_PATH.exists():
        raise FileNotFoundError(f"Data folder not found: {BASE_PATH}")

    if not EXCEL_FILE.exists():
        raise FileNotFoundError(f"Summary file not found: {EXCEL_FILE}")

    # Read the first worksheet
    summary_df = pd.read_excel(EXCEL_FILE, sheet_name=0, engine="openpyxl")
    print("The first worksheet has been loaded.")

    if "Country" not in summary_df.columns:
        raise ValueError("Column 'Country' was not found in the first worksheet.")

    if TARGET_COL not in summary_df.columns:
        available_columns = ", ".join(str(column) for column in summary_df.columns)
        raise ValueError(
            f"Column '{TARGET_COL}' was not found in the first worksheet. "
            f"Available columns: {available_columns}"
        )

    country_list = sorted(
        directory.name for directory in BASE_PATH.iterdir() if directory.is_dir()
    )

    if not country_list:
        print(f"No country folders found under: {BASE_PATH}")
        return

    print("\nExtracting country-level features...")

    tasks = [(country, selected_factors, BASE_PATH) for country in country_list]
    num_processes = min(len(country_list), cpu_count(), 16)

    with Pool(processes=num_processes) as pool:
        country_results = list(
            tqdm(
                pool.imap(process_single_country_dynamic, tasks),
                total=len(tasks),
                desc="Countries",
            )
        )

    valid_results = [result for result in country_results if result is not None]

    if not valid_results:
        print("Error: No valid country-level regressors were generated.")
        return

    all_regressors = pd.DataFrame(valid_results)

    try:
        print("\nMerging data and running the linear regression...")

        summary_df["R2OS_raw"] = summary_df[TARGET_COL].apply(parse_r2os)

        final_df = pd.merge(
            summary_df[["Country", "R2OS_raw"]],
            all_regressors,
            left_on="Country",
            right_on="country",
            how="inner",
        )

        final_df = final_df.dropna(
            subset=["R2OS_raw"] + selected_factors
        ).reset_index(drop=True)

        print(f"Valid observations: {len(final_df)}")

        if final_df.empty:
            print("Error: No observations remain after merging.")
            return

        feature_std = final_df[selected_factors].std()
        invalid_std = feature_std[(feature_std == 0) | feature_std.isna()].index.tolist()

        if invalid_std:
            print(f"Error: Factors cannot be standardized: {', '.join(invalid_std)}")
            return

        # Standardize the explanatory variables
        final_df.loc[:, selected_factors] = final_df[selected_factors].apply(
            lambda column: (column - column.mean()) / column.std()
        )

        y = final_df["R2OS_raw"]
        x = sm.add_constant(final_df[selected_factors])

        model = sm.OLS(y, x).fit()

        print("\n" + "*" * 80)
        print("Linear Regression (OLS) Results")
        print(model.summary())
        print("*" * 80)

        result_df = pd.DataFrame({
            "Variable": model.params.index,
            "Coefficient": model.params.values.round(4),
            "t-statistic": model.tvalues.values.round(3),
        })

        stats_df = pd.DataFrame({
            "Variable": [
                "---",
                "R-squared",
                "Adj. R-squared",
                "F-statistic",
                "F-test p-value",
                "Observations",
            ],
            "Coefficient": [
                None,
                round(model.rsquared, 4),
                round(model.rsquared_adj, 4),
                round(model.fvalue, 4) if pd.notna(model.fvalue) else None,
                round(model.f_pvalue, 4) if pd.notna(model.f_pvalue) else None,
                int(model.nobs),
            ],
            "t-statistic": [None] * 6,
        })

        final_result = pd.concat([result_df, stats_df], ignore_index=True)

        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

        factor_tag = "_".join(selected_factors)
        report_path = OUTPUT_ROOT / f"linear_result_{factor_tag}.xlsx"

        final_result.to_excel(
            report_path,
            sheet_name="Linear Result",
            index=False,
            engine="openpyxl",
        )

        print(f"\nLinear regression result saved to: {report_path}")

    except Exception as error:
        print(f"\nError: {error}")
        traceback.print_exc()

if __name__ == "__main__":
    main()