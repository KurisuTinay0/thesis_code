import pandas as pd
import numpy as np
import warnings
from pathlib import Path
import scipy.stats as stats

warnings.filterwarnings("ignore")


# root:thesis_code/scripts/CW_test.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# data path
DATA_ROOT = PROJECT_ROOT / "data" / "raw"

# SF forecast path
SF_ROOT = PROJECT_ROOT/"results"/"forecasts"/"sf"/"longshort"

# hyperparameters
K_MAX = 3
NSLICES = 3

# output path
OUTPUT_FILE = PROJECT_ROOT/"results"/"forecasts"/"Global_JF_R2OS_CW_Summary_longshort.xlsx"

def clark_west_test(actual, pred_pm, pred_model):

    # error terms
    e1 = actual - pred_pm
    e2 = actual - pred_model

    # Adjusted Loss Differential
    f = (e1**2)-(e2**2)+(pred_pm-pred_model)**2
    
    # mean, variance, and sample size
    f_mean = np.mean(f)
    f_var = np.var(f, ddof=1)
    n = len(f)

    if f_var == 0:
        return np.nan, np.nan

    t_stat = f_mean / np.sqrt(f_var / n)

    # We are interested in whether the testing model
    # significantly outperforms the benchmark model,
    # so we use a one-sided test
    p_val = stats.t.sf(t_stat, df = n - 1)

    return t_stat, p_val


def calculate_r2os():
    # all country
    country_dirs = [directory for directory in DATA_ROOT.iterdir() if directory.is_dir()]

    print("\n" + "=" * 50)
    print(f"Processing: [short], Kmax={K_MAX}, nslices={NSLICES}, R2_os and CW test")
    print("=" * 50)

    results = []

    for country_dir in country_dirs:
        country = country_dir.name

        # root path of the benchmark model
        pm_file = country_dir/f"{country}_forecast_pm.csv"

        # root path of the testing model
        model_file = SF_ROOT/country/(f"{country}_Kmax{K_MAX}"f"_nslices{NSLICES}.csv")

        # if the file does not exist, skip this country
        if not pm_file.exists() or not model_file.exists():
            print(f"Error: {country}: data missing")
            continue

        try:
            # data loading
            df_pm = pd.read_csv(pm_file)
            df_model = pd.read_csv(model_file)

            # standardize date columns to datetime
            df_pm["date"] = pd.to_datetime(df_pm["date"])

            df_model["date"] = pd.to_datetime(df_model["date"])

            # select only necessary columns and rename
            df_pm = df_pm[["date", "pm_forecast"]]

            df_model = df_model[["date","actual","forecast_L1"]].rename(columns={"forecast_L1": "forecast_model"})

            # merge the two dataframes on date
            merged = pd.merge(df_pm,df_model,on="date",how="inner")
            merged = merged.dropna()

            if merged.empty:
                print(f"Error: {country}: merged data is empty")
                continue

            # extract actual, benchmark prediction,
            # and model prediction
            actual = merged["actual"].values
            pred_pm = merged["pm_forecast"].values
            pred_model = merged["forecast_model"].values

            # calculate MSFE for both models
            msfe_model = np.mean((actual - pred_model) ** 2)
            msfe_pm = np.mean((actual - pred_pm) ** 2)

            if msfe_pm == 0:
                r2os = np.nan
            else:
                r2os = 1.0 - (msfe_model / msfe_pm)

            # CW test
            cw_t_stat, cw_p_val = clark_west_test(actual,pred_pm,pred_model)

            # Determine significance stars
            # based on p-value
            stars = ""

            if not np.isnan(cw_p_val):
                if cw_p_val <= 0.01:
                    stars = "***"
                elif cw_p_val <= 0.05:
                    stars = "**"
                elif cw_p_val <= 0.10:
                    stars = "*"

            # results append
            results.append({
                'Country': country,
                'Start_Date': merged['date'].min().strftime('%Y-%m-%d'),
                'End_Date': merged['date'].max().strftime('%Y-%m-%d'),
                'MSFE_Model': msfe_model,
                'MSFE_PM': msfe_pm,
                'R2_OS(%)': r2os * 100,
                'CW_t_stat': cw_t_stat,
                'CW_p_value': cw_p_val,
                'Significance': stars
            })

        except Exception as e:
            print("Error processing country:", country, "Error:", e)

    # result saving
    if results:
        results_df = pd.DataFrame(results)

        # sort the results by R2_OS(%) in descending order
        results_df = results_df.sort_values(by="R2_OS(%)",ascending=False,).reset_index(drop=True)

        OUTPUT_FILE.parent.mkdir(parents=True,exist_ok=True,)

        results_df.to_excel(OUTPUT_FILE,sheet_name="Summary",index=False,engine="openpyxl")

        print(f"\n mission completed, results saved to: {OUTPUT_FILE}")

    else:
        print("\n Error, No valid results to save. Please check the input data and try again.")

if __name__ == "__main__":
    calculate_r2os()