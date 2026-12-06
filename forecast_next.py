"""
DailyCater: forecast the NEXT services (real future, no known demand)
=====================================================================
    python forecast_next.py                    # 7 days starting TODAY (your computer's date)
    python forecast_next.py --days 14          # 14 days starting today
    python forecast_next.py --start 2026-12-20 # start from a chosen date

If your data ends before today, the days in between are forecasted first (their
forecasts feed the lag features) and only the days from today on are saved.
The fewer days since your last real record, the more reliable the forecast.

Needs the files created by train_xgboost_meal_demand.py (model_outputs/) and
generate_daily_meal_demand.py in the same folder.

How the future inputs are built
  * Calendar (weekday, holidays, Ramadan, exams, summer break): from the same
    rules as the data generator. Ramadan 2026 (approx. 18 Feb - 19 Mar) is added.
  * Lag / rolling features: computed from real history; for day 2+ the previous
    FORECASTS are used (recursive forecasting).
  * Weather: not known in advance -> seasonal average temperature, no rain.
  * Promotions / special events: assumed none, unless you list them in
    data/planned_inputs.csv  (columns: date, [promotion], [is_special_event],
    [temperature_c], [rainfall_mm], [weather])  -> applies to all centers.
  * Price: usual (median) price of each menu item.

Outputs
  model_outputs/forecast_next_service.csv   breakfast / lunch / dinner totals + interval
  model_outputs/forecast_next_items.csv     same, per menu item
"""
import argparse
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

import generate_daily_meal_demand as G

DATA = Path("data/daily_meal_demand.csv")
PLANNED = Path("data/planned_inputs.csv")
OUT = Path("model_outputs")
KEYS = ["center_id", "service", "menu_item"]
if not any(w[0].startswith("2026") for w in G.RAMADAN_WINDOWS):   # approximate, simulation only
    G.RAMADAN_WINDOWS.append(("2026-02-18", "2026-03-19"))


def load_models():
    cfg = joblib.load(OUT / "model_config.joblib")
    models = {}
    for name, f in [("point", "xgb_point_model.json"), ("low", "xgb_q_low.json"), ("high", "xgb_q_high.json")]:
        m = xgb.XGBRegressor(); m.load_model(OUT / f); models[name] = m
    return cfg, models


def build_day(day, static, hist, price_default, price_median, planned):
    df = static.copy()
    cal = G.calendar_features(day.date())
    for k, v in cal.items():
        df[k] = v
    df["date"] = day

    doy = day.dayofyear
    df["temperature_c"] = round(18 + 11 * np.sin(2 * np.pi * (doy - 100) / 365.25), 1)
    df["rainfall_mm"] = 0.0
    df["weather"] = "clear"
    df["is_special_event"] = 0
    df["promotion"] = 0
    df["homepage_featured"] = 0
    df["price_dzd"] = df["menu_item"].map(price_default)
    if day in planned.index:                                   # manager-provided plans
        for col, val in planned.loc[day].dropna().items():
            df[col] = val
        if "promotion" in planned.columns and planned.loc[day].get("promotion", 0) == 1:
            df["price_dzd"] = (df["price_dzd"] * 0.9).round()

    arr = [hist[tuple(r)] for r in df[KEYS].to_numpy()]
    df["lag_1"] = [a[-1] for a in arr]
    df["lag_7"] = [a[-7] for a in arr]
    df["lag_14"] = [a[-14] for a in arr]
    df["rolling_mean_7"] = [np.mean(a[-7:]) for a in arr]
    df["rolling_mean_28"] = [np.mean(a[-28:]) for a in arr]

    # engineered features (identical to training)
    df["day_of_month"] = day.day
    df["day_of_year"] = doy
    df["is_month_start"] = int(day.is_month_start)
    df["is_month_end"] = int(day.is_month_end)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["trend_7_28"] = df["rolling_mean_7"] / df["rolling_mean_28"].replace(0, np.nan)
    df["lag_1_vs_lag_7"] = df["lag_1"] / df["lag_7"].replace(0, np.nan)
    df["price_rel"] = df["price_dzd"] / df["menu_item"].map(price_median)
    return df


def predict(df, cfg, models):
    X = df.copy()
    for col, cats in cfg["categories"].items():
        X[col] = pd.Categorical(X[col], categories=cats)
    X = X[cfg["features"]]
    pred = np.maximum(models["point"].predict(X), 0)
    lo, hi = models["low"].predict(X), models["high"].predict(X)
    corr = cfg["conformal_correction"]
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    out = df[["date"] + KEYS + ["is_public_holiday", "holiday_name", "is_ramadan", "is_exam_period",
                                "is_special_event", "promotion"]].copy()
    out["pred"] = pred
    out["pred_lower"] = np.minimum(np.maximum(0, lo - corr), pred)
    out["pred_upper"] = np.maximum(hi + corr, pred)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7, help="number of days to show, starting at --start")
    ap.add_argument("--start", default=None, help="first day to show (default: today)")
    args = ap.parse_args()
    days = args.days

    raw = pd.read_csv(DATA, parse_dates=["date"]).sort_values(["date"] + KEYS)
    last = raw["date"].max()
    static = raw.drop_duplicates(KEYS, keep="last")[
        KEYS + ["city", "center_type", "center_size_index", "meal_category", "menu_popularity_index"]
    ].reset_index(drop=True)
    price_median = raw.groupby("menu_item")["price_dzd"].median()
    price_default = raw[raw["promotion"] == 0].groupby("menu_item")["price_dzd"].median().round()
    hist = {k: g["demand_meals"].to_numpy(float)[-28:].tolist() for k, g in raw.groupby(KEYS)}
    planned = (pd.read_csv(PLANNED, parse_dates=["date"]).set_index("date")
               if PLANNED.exists() else pd.DataFrame())
    cfg, models = load_models()
    k = cfg["service_scale_k"]

    start = max(pd.Timestamp(args.start or date.today()).normalize(), last + pd.Timedelta(days=1))
    gap = (start - last).days - 1          # days with no real record before the first shown day
    n_total = (start - last).days + days - 1
    print(f"Last known record: {last.date()} | forecast starts: {start.date()} | "
          f"showing {days} day(s)")
    if gap > 0:
        print(f"WARNING: {gap} day(s) between the last record and {start.date()}. Those days are "
              "forecasted first, so results are less reliable. Add the real counts to the data file "
              "to improve them.")
    frames = []
    for h in range(1, n_total + 1):
        day = last + pd.Timedelta(days=h)
        res = predict(build_day(day, static, hist, price_default, price_median, planned), cfg, models)
        for key, p in zip(map(tuple, res[KEYS].to_numpy()), res["pred"]):
            hist[key].append(float(p))                        # recursive: forecast becomes tomorrow's lag
        if day >= start:                                      # keep only the days from "today" on
            res["days_since_last_record"] = h
            res["horizon_day"] = (day - start).days + 1
            frames.append(res)
    items = pd.concat(frames, ignore_index=True)

    svc = (items.groupby(["date", "horizon_day", "days_since_last_record", "center_id", "service"])
                .agg(pred=("pred", "sum"), lo=("pred_lower", "sum"), hi=("pred_upper", "sum"),
                     is_public_holiday=("is_public_holiday", "max"), holiday_name=("holiday_name", "first"),
                     is_ramadan=("is_ramadan", "max"), is_exam_period=("is_exam_period", "max"))
                .reset_index())
    # service-level calibrated interval (same rule as in training)
    svc["pred_lower"] = np.maximum(0, svc["pred"] - k * (svc["pred"] - svc["lo"]))
    svc["pred_upper"] = svc["pred"] + k * (svc["hi"] - svc["pred"])
    svc = svc.drop(columns=["lo", "hi"])

    OUT.mkdir(exist_ok=True)
    num = ["pred", "pred_lower", "pred_upper"]
    items[num] = items[num].round(1); svc[num] = svc[num].round(1)
    items.to_csv(OUT / "forecast_next_items.csv", index=False)
    svc.to_csv(OUT / "forecast_next_service.csv", index=False)

    first = svc[svc["horizon_day"] == 1]
    print(f"\nFIRST DAY ({first['date'].iloc[0].date()}), meals to prepare (forecast [80% interval]):")
    for c, g in first.groupby("center_id"):
        txt = " | ".join(f"{r.service}: {r.pred:.0f} [{r.pred_lower:.0f}-{r.pred_upper:.0f}]"
                         for r in g.sort_values("service").itertuples())
        print(f"  {c}: {txt}")
    print(f"\nSaved: {OUT / 'forecast_next_service.csv'} and forecast_next_items.csv")
    print("Note: the interval is calibrated for a day-ahead forecast (1 day after the last real record); "
          "other days use forecasted history and are less reliable.")


if __name__ == "__main__":
    main()