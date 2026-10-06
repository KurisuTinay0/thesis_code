# Sufficient Forecasting for Equity Premium Prediction
This repository contains the code, processed data, and empirical results for my undergraduate thesis on the stability of equity premium forecasts based on anomaly portfolios.
The project evaluates whether a large set of anomaly portfolio returns can improve out-of-sample equity premium prediction across international equity markets. The main forecasting methods include sufficient forecasting with sliced inverse regression, Elastic Net, forecast combinations, principal components, partial least squares, and spline regression. 
Note: sufficient forecasting model results are not included in my thesis.

## Project Structure
thesis_code/
├── data/
│   └── raw/
│       ├── ARE/
│       ├── USA/
│       └── ...
├── results/
│   └── forecasts/
│       ├── sf/
│       ├── jf/
│       └── spline/
├── scripts/
│   ├── run_cw_test.py
│   ├── run_hyper_parameter.py
│   ├── run_jf_forecast.py
│   ├── run_linear_regression.py
│   ├── run_logit_regression.py
│   ├── run_mean_variance_decomposition.py
│   ├── run_multi_combine.py
│   ├── run_sf_forecast.py
│   └── run_spline_regression.py
├── src/
│   ├── get_k.py
│   ├── sf_sir.py
│   └── sir_cov.py
├── .gitignore
└── README.md

## Scripts
run_cw_test.py: Calculates out-of-sample R-squared values and Clark-West test statistics. 
run_hyper_parameter.py: Selects forecasting hyperparameters using the validation sample. 
run_jf_forecast.py: Runs benchmark forecasting methods, including Elastic Net, forecast combinations, principal components, and partial least squares.
run_linear_regression.py： Runs cross-country OLS regressions to examine the determinants of forecasting performance. 
run_logit_regression.py： Runs cross-country Logit regressions for whether the out-of-sample R-squared is positive. 
run_mean_variance_decomposition.py: Compares forecast bias, variance, and mean squared error across sufficient-dimension specifications.
run_multi_combine.py: Combines JF forecasts using OLS, Elastic Net, Lasso, and Ridge regressions. 
run_sf_forecast.py: Runs the sufficient forecasting model based on sliced inverse regression. 
run_spline_regression.py: Runs nonlinear spline forecasting models. 

## Source Modules
get_k.py： Selects the sufficient dimension used in the forecasting model. 
sf_sir.py： Implements the main sufficient forecasting and sliced inverse regression procedures. 
sir_cov.py： Computes the covariance matrices used in sliced inverse regression. 

## Data
The original stock-level datasets are not included in this repository because of their large size.
The scripts expect country-level processed data to follow this structure:
data/raw/ARE/
├── ARE_factor_return_long.csv
├── ARE_factor_return_short.csv
├── ARE_factor_return_longshort.csv
├── ARE_forecast_pm.csv
└── ARE_mkt_exc_ret.csv

## Data Frequency
All return series used in the forecasting analysis are converted to monthly frequency.
The factor portfolios are constructed from stock-level anomaly characteristics. Stocks are sorted into decile portfolios using lagged characteristics, and portfolio returns are value-weighted using lagged market capitalization.

## Typical Workflow
1. Prepare country-level monthly factor returns and market excess returns
2. Select forecasting hyperparameters
3. Run sufficient forecasting models
4. Run benchmark forecasting models
5. Calculate out-of-sample R-squared values and Clark-West tests
6. Run cross-country regressions and additional analyses

## Output
Forecast results are saved under: results/forecasts/
Examples:
results/forecasts/sf/short/ARE/
results/forecasts/jf/short/ARE/
results/forecasts/spline/short/ARE/

## Author
Chengyang Li
Undergraduate thesis project.
