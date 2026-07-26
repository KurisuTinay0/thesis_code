"""Analyze bias, variance, and MSE for SF-SIR forecasts."""
from pathlib import Path
import numpy as np
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "raw"
PRED_ROOT = PROJECT_ROOT / "results" / "forecasts" / "sf" / "short"
OUTPUT_FILE = PROJECT_ROOT / "results" / "forecasts" / "bias_variance_analysis_short.xlsx"

# Forecast parameters
K_MAX = 3
NSLICES = 3
L_VALUES = [1, 2]
MIN_SAMPLES = 10

def load_and_align(country):
    """Load and align actual returns and SF-SIR forecasts by date."""

    actual_file = DATA_ROOT / country / f"{country}_mkt_exc_ret.csv"
    forecast_file = PRED_ROOT / country / f"{country}_Kmax{K_MAX}_nslices{NSLICES}.csv"

    if not actual_file.exists():
        print(f"Error: actual return file missing for {country}: {actual_file}")
        return None

    if not forecast_file.exists():
        print(f"Error: forecast file missing for {country}: {forecast_file}")
        return None

    actual_df = pd.read_csv(actual_file, parse_dates=["date"])
    forecast_df = pd.read_csv(forecast_file, parse_dates=["date"])

    # Rename the forecast file's actual column to avoid duplicate column names
    if "actual" in forecast_df.columns:
        forecast_df = forecast_df.rename(columns={"actual": "actual_from_forecast"})

    merged = pd.merge(forecast_df, actual_df, on="date", how="inner")
    return merged.sort_values("date").reset_index(drop=True)

def calculate_metrics(y_true, y_pred):
    """Calculate squared bias, forecast variance, and mean squared error."""

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mean_true = np.mean(y_true)
    mean_pred = np.mean(y_pred)

    return {
        "Bias2": (mean_pred - mean_true) ** 2,
        "Variance": np.var(y_pred, ddof=1),
        "MSE": np.mean((y_true - y_pred) ** 2),
    }

def build_summary(results_df):
    """Compare L=2 with L=1 for each country."""

    summary = []

    for country in results_df["Country"].unique():
        country_results = results_df[results_df["Country"] == country]

        row_l1 = country_results[country_results["L"] == 1]
        row_l2 = country_results[country_results["L"] == 2]

        if row_l1.empty or row_l2.empty:
            continue

        result_l1 = row_l1.iloc[0]
        result_l2 = row_l2.iloc[0]

        summary.append({
            "Country": country,
            "Bias2_decrease": result_l2["Bias2"] < result_l1["Bias2"],
            "Variance_increase": result_l2["Variance"] > result_l1["Variance"],
            "MSE_increase": result_l2["MSE"] > result_l1["MSE"],
            "Delta_Bias2": result_l2["Bias2"] - result_l1["Bias2"],
            "Delta_Variance": result_l2["Variance"] - result_l1["Variance"],
            "Delta_MSE": result_l2["MSE"] - result_l1["MSE"],
        })

    return pd.DataFrame(summary)

def print_country_comparisons(results_df):
    """Print the L=1 and L=2 results for each country."""

    print("\n" + "=" * 70)
    print("Results: L=1 versus L=2")
    print("=" * 70)

    for country in sorted(results_df["Country"].unique()):
        country_results = results_df[results_df["Country"] == country]

        row_l1 = country_results[country_results["L"] == 1]
        row_l2 = country_results[country_results["L"] == 2]

        if row_l1.empty or row_l2.empty:
            continue

        result_l1 = row_l1.iloc[0]
        result_l2 = row_l2.iloc[0]

        delta_bias2 = result_l2["Bias2"] - result_l1["Bias2"]
        delta_variance = result_l2["Variance"] - result_l1["Variance"]
        delta_mse = result_l2["MSE"] - result_l1["MSE"]

        print(f"\nCountry: {country}")
        print(
            f"  L=1 -> Bias²: {result_l1['Bias2']:.6f}, "
            f"Variance: {result_l1['Variance']:.6f}, "
            f"MSE: {result_l1['MSE']:.6f}"
        )
        print(
            f"  L=2 -> Bias²: {result_l2['Bias2']:.6f}, "
            f"Variance: {result_l2['Variance']:.6f}, "
            f"MSE: {result_l2['MSE']:.6f}"
        )
        print(
            f"  ΔBias²: {delta_bias2:+.6f}, "
            f"ΔVariance: {delta_variance:+.6f}, "
            f"ΔMSE: {delta_mse:+.6f}"
        )

def main():
    """Run the bias-variance analysis for all countries."""

    print("\nProject paths:")
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Actual data  : {DATA_ROOT}")
    print(f"Forecast data: {PRED_ROOT}")
    print(f"Output file  : {OUTPUT_FILE}")

    if not DATA_ROOT.exists():
        raise FileNotFoundError(f"Data folder not found: {DATA_ROOT}")

    if not PRED_ROOT.exists():
        raise FileNotFoundError(f"Forecast folder not found: {PRED_ROOT}")

    countries = sorted(
        directory.name
        for directory in DATA_ROOT.iterdir()
        if directory.is_dir()
    )

    if not countries:
        print(f"No country folders found under: {DATA_ROOT}")
        return

    results = []

    for country in countries:
        data = load_and_align(country)

        if data is None or data.empty:
            print(f"Error {country}: missing or empty data")
            continue

        if "mkt_exc_ret" not in data.columns:
            print(f"Error: missing column 'mkt_exc_ret' for {country}")
            continue

        y_true = data["mkt_exc_ret"].to_numpy(dtype=float)

        for L in L_VALUES:
            forecast_column = f"forecast_L{L}"

            if forecast_column not in data.columns:
                print(f"Error: missing column '{forecast_column}' for {country}")
                continue

            y_pred = data[forecast_column].to_numpy(dtype=float)
            valid_mask = np.isfinite(y_true) & np.isfinite(y_pred)

            if valid_mask.sum() < MIN_SAMPLES:
                print(
                    f"Error: not enough valid samples for "
                    f"{country}, L={L}; skipping"
                )
                continue

            metrics = calculate_metrics(
                y_true[valid_mask],
                y_pred[valid_mask]
            )

            results.append({
                "Country": country,
                "L": L,
                **metrics,
                "n_samples": int(valid_mask.sum()),
            })

    if not results:
        print("No results were computed. Check the data paths and column names.")
        return

    results_df = pd.DataFrame(results)
    summary_df = build_summary(results_df)

    print_country_comparisons(results_df)

    if not summary_df.empty:
        print("\n" + "=" * 70)
        print("Summary")
        print("=" * 70)
        print(f"Total countries: {len(summary_df)}")
        print(f"Bias² decrease share: {summary_df['Bias2_decrease'].mean():.1%}")
        print(f"Variance increase share: {summary_df['Variance_increase'].mean():.1%}")
        print(f"MSE increase share: {summary_df['MSE_increase'].mean():.1%}")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        results_df.to_excel(
            writer,
            sheet_name="Detailed Results",
            index=False
        )
        summary_df.to_excel(
            writer,
            sheet_name="Summary",
            index=False
        )

    print(f"\nResults saved to: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()