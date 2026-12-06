"""
DailyCater: baseline comparison + error analysis
================================================
Run after train_xgboost_meal_demand.py

  python analyze_errors.py

Produces (in model_outputs/analysis/):
  - model_comparison.csv       historical average vs naive vs XGBoost
  - errors_by_condition.csv    error by day type (weekend, holiday, Ramadan...)
  - underestimation_report.csv shortage risk (forecast < actual)
  - worst_days.csv             the 20 worst service-level forecasts
  - several PNG charts
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_PATH = Path("data/daily_meal_demand.csv")
PRED_PATH = Path("model_outputs/test_predictions_item_level.csv")
SERVICE_PATH = Path("model_outputs/test_predictions_service_level.csv")
OUT_DIR = Path("model_outputs/analysis")
TRAIN_VALID_END = "2024-12-31"   # the historical average uses only data BEFORE the test period
KEYS = ["center_id", "service", "menu_item"]


def step(t: str) -> None:
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    return {
        "MAE": np.mean(np.abs(e)),
        "RMSE": np.sqrt(np.mean(e ** 2)),
        "WMAPE_%": 100 * np.sum(np.abs(e)) / np.sum(y),
        "Bias": np.mean(e),
        "Underestimation_rate_%": 100 * np.mean(e < 0),
    }


# ---------------------------------------------------------------- load + baselines
def load() -> pd.DataFrame:
    step("1. Load data and build the three methods")
    raw = pd.read_csv(DATA_PATH, parse_dates=["date"])
    pred = pd.read_csv(PRED_PATH, parse_dates=["date"])

    hist = raw[raw["date"] <= TRAIN_VALID_END]

    # Baseline A: HISTORICAL AVERAGE (the baseline the project brief asks for)
    # mean demand per center x service x item x day of week, from the past only
    avg_dow = (hist.groupby(KEYS + ["day_of_week"])["demand_meals"].mean()
                   .rename("baseline_hist_avg").reset_index())

    # Baseline B: same weekday last week (lag_7); Baseline C: last 28-day mean
    ctx_cols = KEYS + ["date", "day_of_week", "lag_7", "rolling_mean_28", "is_weekend",
                       "is_public_holiday", "is_ramadan", "is_exam_period", "is_summer_break",
                       "is_special_event", "promotion", "weather", "month", "center_type",
                       "temperature_c", "rainfall_mm"]
    df = pred.merge(raw[ctx_cols], on=KEYS + ["date"], how="left")
    df = df.merge(avg_dow, on=KEYS + ["day_of_week"], how="left")
    df = df.rename(columns={"pred": "xgboost", "lag_7": "baseline_naive_lag7",
                            "rolling_mean_28": "baseline_mean28"})
    df = df.dropna(subset=["baseline_hist_avg", "baseline_naive_lag7", "baseline_mean28"])
    print(f"Test rows used (same rows for every method): {len(df):,}")
    return df


# ---------------------------------------------------------------- comparison
def compare_methods(df: pd.DataFrame) -> None:
    step("2. Method comparison (same test rows, same metrics)")
    methods = {
        "Historical average (weekday)": "baseline_hist_avg",
        "Naive: same day last week": "baseline_naive_lag7",
        "Mean of last 28 days": "baseline_mean28",
        "XGBoost": "xgboost",
    }
    rows = []
    for level in ["item", "service"]:
        if level == "item":
            d = df
            act = "actual"
            cols = methods
        else:
            agg = {"actual": ("actual", "sum")}
            agg.update({k: (v, "sum") for k, v in methods.items()})
            d = df.groupby(["date", "center_id", "service"]).agg(**agg).reset_index()
            act = "actual"
            cols = {k: k for k in methods}
        for name, col in cols.items():
            rows.append({"level": level, "method": name, **metrics(d[act], d[col])})
    res = pd.DataFrame(rows).round(2)
    print(res.to_string(index=False))

    base = res[(res.level == "service") & (res.method == "Historical average (weekday)")]["MAE"].iloc[0]
    best = res[(res.level == "service") & (res.method == "XGBoost")]["MAE"].iloc[0]
    print(f"\nMAE improvement of XGBoost over the historical average (service level): "
          f"{100 * (base - best) / base:.1f}%")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT_DIR / "model_comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4))
    s = res[res.level == "service"]
    ax.barh(s["method"], s["MAE"], color=["#adb5bd", "#adb5bd", "#adb5bd", "#2a6f97"])
    ax.set_xlabel("MAE (meals per service)")
    ax.set_title("Service-level MAE on test set (2025)")
    fig.tight_layout(); fig.savefig(OUT_DIR / "method_comparison.png", dpi=140); plt.close(fig)


# ---------------------------------------------------------------- error analysis
def service_level(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["date", "center_id", "service"])
    out = g.agg(actual=("actual", "sum"), pred=("xgboost", "sum"),
                lo=("pred_lower", "sum"), hi=("pred_upper", "sum"),
                is_weekend=("is_weekend", "max"), is_public_holiday=("is_public_holiday", "max"),
                is_ramadan=("is_ramadan", "max"), is_exam_period=("is_exam_period", "max"),
                is_summer_break=("is_summer_break", "max"), is_special_event=("is_special_event", "max"),
                promotion=("promotion", "max"), weather=("weather", "first"),
                month=("month", "first"), center_type=("center_type", "first")).reset_index()
    # Use the CALIBRATED service-level interval produced by the training script
    cal = pd.read_csv(SERVICE_PATH, parse_dates=["date"])[
        ["date", "center_id", "service", "pred_lower", "pred_upper"]]
    out = out.drop(columns=["lo", "hi"]).merge(cal, on=["date", "center_id", "service"], how="left")
    out = out.rename(columns={"pred_lower": "lo", "pred_upper": "hi"})
    out["error"] = out["pred"] - out["actual"]
    out["abs_error"] = out["error"].abs()
    out["pct_error"] = 100 * out["error"] / out["actual"].replace(0, np.nan)
    out["outside_interval"] = (out["actual"] < out["lo"]) | (out["actual"] > out["hi"])
    return out


def errors_by_condition(svc: pd.DataFrame) -> None:
    step("3. Where is the model less accurate? (service level)")
    conditions = {
        "weekend": "is_weekend", "public_holiday": "is_public_holiday", "ramadan": "is_ramadan",
        "exam_period": "is_exam_period", "summer_break": "is_summer_break",
        "special_event": "is_special_event", "promotion": "promotion",
    }
    rows = []
    for label, col in conditions.items():
        for val, g in svc.groupby(col):
            if len(g) < 10:
                continue
            rows.append({"condition": label, "value": int(val), "n": len(g),
                         "MAE": g["abs_error"].mean(),
                         "WMAPE_%": 100 * g["abs_error"].sum() / g["actual"].sum(),
                         "Bias": g["error"].mean(),
                         "Underest_%": 100 * (g["error"] < 0).mean(),
                         "Outside_80%_interval_%": 100 * g["outside_interval"].mean()})
    for w, g in svc.groupby("weather"):
        rows.append({"condition": "weather", "value": w, "n": len(g), "MAE": g["abs_error"].mean(),
                     "WMAPE_%": 100 * g["abs_error"].sum() / g["actual"].sum(), "Bias": g["error"].mean(),
                     "Underest_%": 100 * (g["error"] < 0).mean(),
                     "Outside_80%_interval_%": 100 * g["outside_interval"].mean()})
    res = pd.DataFrame(rows).round(2)
    print(res.to_string(index=False))
    res.to_csv(OUT_DIR / "errors_by_condition.csv", index=False)

    # chart: WMAPE when condition is ON
    on = res[res["value"].astype(str).isin(["1", "rainy", "light_rain"])]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    overall = 100 * svc["abs_error"].sum() / svc["actual"].sum()
    labels = on["condition"] + np.where(on["condition"] == "weather", ":" + on["value"].astype(str), "")
    ax.barh(labels, on["WMAPE_%"], color="#2a6f97")
    ax.axvline(overall, color="red", ls="--", label=f"overall {overall:.1f}%")
    ax.set_xlabel("WMAPE %"); ax.set_title("Error when the condition is active"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT_DIR / "error_by_condition.png", dpi=140); plt.close(fig)


def underestimation(svc: pd.DataFrame) -> None:
    step("4. Underestimation analysis (shortage risk)")
    under = svc[svc["error"] < 0]
    print(f"Days with forecast < actual     : {100 * len(under) / len(svc):.1f}% of services")
    print(f"Mean shortfall when under       : {under['error'].abs().mean():.1f} meals "
          f"({100 * (under['error'].abs() / under['actual']).mean():.1f}% of demand)")
    print(f"Shortfall > 10% of demand       : {100 * (under['error'].abs() / under['actual'] > 0.10).sum() / len(svc):.1f}% of services")
    print(f"Actual above the upper bound    : {100 * (svc['actual'] > svc['hi']).mean():.1f}% (expected ~10%)")
    print(f"Actual below the lower bound    : {100 * (svc['actual'] < svc['lo']).mean():.1f}% (expected ~10%)")

    # What if the manager prepares the UPPER bound instead of the point forecast?
    print("\nPolicy comparison: what to prepare?")
    rows = []
    for name, qty in {"point forecast": svc["pred"], "upper bound (P90)": svc["hi"],
                      "midpoint of point & upper": (svc["pred"] + svc["hi"]) / 2}.items():
        shortage = np.maximum(svc["actual"] - qty, 0)
        waste = np.maximum(qty - svc["actual"], 0)
        rows.append({"prepare": name,
                     "shortage_days_%": 100 * (shortage > 0).mean(),
                     "meals_short_%_of_demand": 100 * shortage.sum() / svc["actual"].sum(),
                     "waste_%_of_demand": 100 * waste.sum() / svc["actual"].sum()})
    pol = pd.DataFrame(rows).round(2)
    print(pol.to_string(index=False))
    pol.to_csv(OUT_DIR / "underestimation_report.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(svc["error"], bins=60, color="#2a6f97")
    ax.axvline(0, color="red", ls="--")
    ax.set_xlabel("Forecast - actual (meals)  [<0 = shortage risk]")
    ax.set_title("Distribution of service-level errors")
    fig.tight_layout(); fig.savefig(OUT_DIR / "error_distribution.png", dpi=140); plt.close(fig)


def worst_days(svc: pd.DataFrame) -> None:
    step("5. Typical failure cases: 20 worst services")
    w = svc.sort_values("abs_error", ascending=False).head(20)
    cols = ["date", "center_id", "service", "actual", "pred", "lo", "hi", "error",
            "is_special_event", "is_public_holiday", "is_ramadan", "promotion", "weather"]
    num = {c: 1 for c in ["actual", "pred", "lo", "hi", "error"]}
    print(w[cols].round(num).to_string(index=False))
    w[cols].round(num).to_csv(OUT_DIR / "worst_days.csv", index=False)
    print("\nShare of the 100 worst services with a special event / holiday / Ramadan:")
    w100 = svc.sort_values("abs_error", ascending=False).head(100)
    for c in ["is_special_event", "is_public_holiday", "is_ramadan", "is_weekend"]:
        print(f"  {c:20s} {100 * w100[c].mean():5.1f}%   (overall: {100 * svc[c].mean():.1f}%)")

    # error over time
    monthly = svc.groupby(svc["date"].dt.to_period("M")).apply(
        lambda g: 100 * g["abs_error"].sum() / g["actual"].sum())
    fig, ax = plt.subplots(figsize=(8, 3.5))
    monthly.plot(ax=ax, marker="o", color="#2a6f97")
    ax.set_ylabel("WMAPE %"); ax.set_title("Monthly service-level error (2025)")
    fig.tight_layout(); fig.savefig(OUT_DIR / "error_over_time.png", dpi=140); plt.close(fig)


def main() -> None:
    df = load()
    compare_methods(df)
    svc = service_level(df)
    errors_by_condition(svc)
    underestimation(svc)
    worst_days(svc)
    print(f"\nAll analysis files saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()