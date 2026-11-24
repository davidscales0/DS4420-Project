#!/usr/bin/env python3
"""Reference analysis for studying AR(p) forecasting of FluSurv-NET weekly rates.

IMPORTANT: DS4420's project guidelines prohibit submitting general-purpose
AI-generated assignment materials. Do not submit this generated reference
script as your own work. Independently implement/verify approved work.

This is an independent AR(p) ordinary-least-squares demonstration. It uses
NumPy for fitting and not a prebuilt forecasting estimator.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

TRAIN_SEASONS = [
    "2009-10", "2010-11", "2011-12", "2012-13",
    "2013-14", "2014-15", "2015-16",
]
VALIDATION_SEASONS = ["2016-17"]
TEST_SEASONS = ["2017-18", "2018-19"]
MAX_LAG = 6
GROUP_COLUMNS = [
    "AGE CATEGORY", "SEX CATEGORY", "RACE CATEGORY", "VIRUS TYPE CATEGORY",
]


def read_overall_rates(csv_path: Path) -> pd.DataFrame:
    # CDC's first two lines contain metadata, not the CSV column headers.
    raw = pd.read_csv(csv_path, skiprows=2, on_bad_lines="skip", low_memory=False)
    missing = set(["NETWORK", "YEAR", "YEAR.1", "WEEK", "WEEKLY RATE", *GROUP_COLUMNS]) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {sorted(missing)}")

    overall = raw["NETWORK"].eq("FluSurv-NET") & raw[GROUP_COLUMNS].eq("Overall").all(axis=1)
    data = raw.loc[overall, ["YEAR", "YEAR.1", "WEEK", "WEEKLY RATE"]].copy()
    data.columns = ["season", "year", "week", "rate"]
    data["year"] = pd.to_numeric(data["year"], errors="raise").astype(int)
    data["week"] = pd.to_numeric(data["week"], errors="raise").astype(int)
    data["rate"] = pd.to_numeric(data["rate"], errors="raise")
    data = data.sort_values(["year", "week"]).reset_index(drop=True)
    data["season_week"] = data.groupby("season", sort=False).cumcount() + 1
    if data.duplicated(["year", "week"]).any():
        raise ValueError("Duplicate year/week entries in overall weekly observations")
    if data["rate"].isna().any():
        raise ValueError("Weekly rate contains missing values")
    return data


def add_lags(data: pd.DataFrame, p: int) -> pd.DataFrame:
    """Create lags *within* flu seasons; never link distinct seasons."""
    lagged = data.copy()
    for lag in range(1, p + 1):
        lagged[f"lag_{lag}"] = lagged.groupby("season", sort=False)["rate"].shift(lag)
    return lagged.dropna(subset=[f"lag_{i}" for i in range(1, p + 1)])


def features(data: pd.DataFrame, p: int) -> np.ndarray:
    lag_values = data[[f"lag_{i}" for i in range(1, p + 1)]].to_numpy(dtype=float)
    return np.column_stack((np.ones(len(data)), lag_values))


def fit_ols_ar(train: pd.DataFrame, p: int) -> np.ndarray:
    """Fit an AR(p) using least squares, not a forecasting-model package."""
    X = features(train, p)
    y = train["rate"].to_numpy(dtype=float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def predict_week_ahead(data: pd.DataFrame, p: int, beta: np.ndarray) -> np.ndarray:
    # Conditional next-week predictions use observed previous weeks.
    # They are NOT forecasts of an entire season made at the season's start.
    return np.maximum(0.0, features(data, p) @ beta)


def mae(y, yhat) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(yhat))))


def rmse(y, yhat) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(y) - np.asarray(yhat)))))


def seasonal_plot(data: pd.DataFrame, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for season, group in data.groupby("season", sort=False):
        ax.plot(group["season_week"], group["rate"], label=season, linewidth=1.6)
    ax.set(
        title="FluSurv-NET: weekly influenza-associated hospitalization rates",
        xlabel="Week within recorded influenza surveillance season",
        ylabel="Weekly hospitalization rate per 100,000",
    )
    ax.grid(alpha=0.2)
    ax.legend(title="Flu season", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def predicted_plot(test: pd.DataFrame, lag: int, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for i, (season, part) in enumerate(test.groupby("season", sort=False)):
        x = part["season_week"].to_numpy() + i * 34
        ax.set_prop_cycle(None)  # same default colors for each season
        ax.plot(x, part["rate"], linewidth=2, label="Observed" if i == 0 else None)
        ax.plot(x, part["predicted"], linestyle="--", linewidth=2,
                label=f"AR({lag}) week-ahead forecast" if i == 0 else None)
        ax.text(x.mean(), 1.02, season, transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=10)
    ax.axvspan(31, 40, alpha=0.04)
    ax.set(
        title="One-week-ahead AR predictions on two held-out flu seasons",
        xlabel="Week within season (seasons shown with a gap)",
        ylabel="Weekly hospitalization rate per 100,000",
        ylim=(0, None),
    )
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=Path(__file__).resolve().parent / "data" / "FluSurveillance_Custom_Download_Data.csv")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    data = read_overall_rates(args.data)
    print(f"Overall weekly observations: {len(data)}, flu seasons: {data.season.nunique()}")
    print("Season observations: ", data.groupby("season", sort=False).size().to_dict())
    print("Observed max weekly rate: ", data.rate.max())
    seasonal_plot(data, args.output / "flu_ts_seasonal_overview.png")

    # Fair lag selection: same 24 validation week positions for all candidate p.
    validation_rows = []
    for p in range(1, MAX_LAG + 1):
        lagged = add_lags(data, p)
        train = lagged[lagged.season.isin(TRAIN_SEASONS)]
        valid = lagged[lagged.season.isin(VALIDATION_SEASONS)
                       & (lagged.season_week > MAX_LAG)]
        beta = fit_ols_ar(train, p)
        pred = predict_week_ahead(valid, p, beta)
        validation_rows.append({"p": p, "n": len(valid),
                                "MAE": mae(valid.rate, pred),
                                "RMSE": rmse(valid.rate, pred)})
    summary = pd.DataFrame(validation_rows)
    summary.to_csv(args.output / "validation_metrics.csv", index=False)
    print("\nValidation metrics:\n", summary.round(4).to_string(index=False))

    best_p = int(summary.loc[summary.MAE.idxmin(), "p"])
    lagged = add_lags(data, best_p)
    train = lagged[lagged.season.isin(TRAIN_SEASONS)]
    test = lagged[lagged.season.isin(TEST_SEASONS)
                  & (lagged.season_week > MAX_LAG)].copy()
    beta = fit_ols_ar(train, best_p)
    test["predicted"] = predict_week_ahead(test, best_p, beta)
    test["naive_previous_week"] = test.lag_1
    metrics = pd.DataFrame([
        {"model": "Last-week baseline", "MAE": mae(test.rate, test.naive_previous_week),
         "RMSE": rmse(test.rate, test.naive_previous_week)},
        {"model": f"OLS AR({best_p})", "MAE": mae(test.rate, test.predicted),
         "RMSE": rmse(test.rate, test.predicted)},
    ])
    metrics.to_csv(args.output / "test_metrics.csv", index=False)
    test[["season", "year", "week", "rate", "predicted", "naive_previous_week"]].to_csv(
        args.output / "test_weekly_forecasts.csv", index=False)
    print(f"\nSelected p: {best_p}")
    print("AR coefficients [intercept, lag1, ...]:", np.round(beta, 5))
    print(f"Test observations: {len(test)}")
    print(metrics.round(4).to_string(index=False))
    print("Important: this evaluation conditions on previously observed weeks.")
    predicted_plot(test, best_p, args.output / "flu_ar_test_forecast.png")


if __name__ == "__main__":
    main()
