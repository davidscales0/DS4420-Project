# Time Series — FluSurv-NET Hospitalization Forecasting (2009–2019)

**Status: AI-generated study/reference package.** The DS4420 project guidelines
prohibit general-purpose generative AI for the assignment; **do not submit this
package as your independent coursework.** Use it only to understand the approach,
and reproduce your own independently implemented and instructor-permitted work.

## Purpose and scope

The weekly outcome is **laboratory-confirmed influenza-associated hospitalization
rates per 100,000 people in FluSurv-NET surveillance areas**. This does **not**
measure total U.S. hospital capacity, all pneumonia admissions, or a patient's
pneumonia diagnosis. These distinctions must be stated in the team project.

- **Research question:** How well can prior observed weeks predict next week's
  influenza-associated hospitalization rate?
- **Source:** CDC FluView / FluSurv-NET historical surveillance export,
  downloaded Nov 9, 2026.
- **Time span:** 2009–10 through 2018–19 surveillance seasons (10 seasons).
- **Sampling:** 301 observations with `AGE`, `SEX`, `RACE`, `VIRUS TYPE` = `Overall`.
- **Outcome:** `WEEKLY RATE`, not the season-to-date cumulative rate.
- **Key constraint:** Only about 30–31 recorded surveillance weeks per season.
  An AR lag is computed *within a season*, not between successive season files.

## Files

- `data/FluSurveillance_Custom_Download_Data.csv`: Original CDC export, with
  metadata/header notes. Included for reproducibility.
- `run_time_series.py`: Standalone reference pipeline using NumPy OLS for AR(p).
- `time_series_AR.ipynb`: Corresponding explanatory reference notebook.
- `figures/`: Forecast, seasonal plots, and metric outputs created by the script.
- `requirements.txt`: Minimal dependencies.

## Run locally

From inside the `time_series` directory:

```bash
python -m pip install -r requirements.txt
python run_time_series.py
```

Expected created files under `figures/`:

- `flu_ts_seasonal_overview.png`
- `flu_ar_test_forecast.png`
- `validation_metrics.csv`
- `test_metrics.csv`
- `test_weekly_forecasts.csv`

## Reference modeling design (not an approved student submission)

- Train: 2009–10 to 2015–16 seasons.
- Validation: 2016–17 season, 24 comparable weeks, for choosing `p` from 1..6.
- Test: 2017–18 and 2018–19 seasons, 24 weeks per season.
- AR(p) fitted using NumPy linear least-squares; no Scikit-learn or
  statsmodels estimator used.
- Prediction: **rolling one-week-ahead** using *already observed* previous-week
  rates. This is different from fixed-origin, many-week recursive prediction.
- Simple reference baseline: next week's rate is last week's rate.
- Metrics: MAE and RMSE in rate units (per 100,000).

These specific numerical values should be independently checked before being
used in coursework: validation selects AR(2); test MAE 0.4260 and RMSE 0.6093;
last-week baseline MAE 0.6437 and RMSE 0.9100. AR(2) forecasting peak timing
is one week late in both tested seasons, limiting any early-warning claim.

## References

- [CDC FluView Interactive](https://www.cdc.gov/fluview/overview/fluview-interactive.html)
- [CDC FluSurv-NET hospitalization rates](https://gis.cdc.gov/GRASP/Fluview/FluHospRates.html)
- DS4420 Lecture 4: Time Series (AR) & RNNs. Instructor-provided `time_series.ipynb`.
