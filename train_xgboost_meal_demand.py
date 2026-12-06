"""
DailyCater: XGBoost training pipeline for daily meal demand forecasting
=======================================================================
Run the dataset generator first:   python generate_daily_meal_demand.py
Then run this script:              python train_xgboost_meal_demand.py

Steps
  1. Load data
  2. Feature engineering + leakage control
  3. Chronological train / validation / test split
  4. Baseline models (to beat)
  5. Hyperparameter search (time-series cross-validation)
  6. Train final point-forecast model (early stopping)
  7. Evaluate on the test set (item level AND service level)
  8. Prediction intervals (quantile XGBoost + conformal calibration)
  9. Feature importance
 10. Save model + predictions for the dashboard

Requires: pip install xgboost scikit-learn pandas numpy matplotlib joblib
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import ParameterSampler

# ----------------------------- Configuration -----------------------------

SEED = 42
DATA_PATH = Path("data/daily_meal_demand.csv")
OUT_DIR = Path("model_outputs")

TARGET = "demand_meals"
SERIES_KEYS = ["center_id", "service", "menu_item"]

# Chronological split (never shuffle time series!)
TRAIN_END = "2025-06-30"   # train:      2023-01-01 .. 2025-06-30
VALID_END = "2025-12-31"   # validation: 2025-07-01 .. 2025-12-31
                           # test:       2026-01-01 .. 2026-12-05

# Prediction interval: 80 % interval (10th to 90th percentile)
LOWER_Q, UPPER_Q = 0.10, 0.90

# Forecast horizon assumption: day-ahead forecast (yesterday's demand is known).
# If you forecast further ahead (e.g. 7 days), remove "lag_1" from here and
# keep only lags >= horizon.
LAG_FEATURES = ["lag_1", "lag_7", "lag_14", "rolling_mean_7", "rolling_mean_28"]

# Columns that must NEVER be used as inputs.
LEAKAGE_COLS = ["meals_served", "unmet_demand", "leftover_meals"]
# planned_capacity is derived from the (unobserved) expected demand and is
# set by the manager; including it would make the model look better than it is.
EXCLUDE_COLS = LEAKAGE_COLS + ["planned_capacity", "date", "day_name", "city", TARGET]

CATEGORICAL_COLS = [
    "center_id", "center_type", "service", "menu_item",
    "meal_category", "holiday_name", "weather",
]

N_SEARCH_ITER = 5   # increase (30-50) for a more thorough search


def step(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


# ----------------------------- Step 1: load -----------------------------

def load_data() -> pd.DataFrame:
    step("STEP 1: Load data")
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run `python generate_daily_meal_demand.py` first."
        )
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.sort_values(["date"] + SERIES_KEYS).reset_index(drop=True)
    print(f"Rows: {len(df):,} | Columns: {df.shape[1]}")
    print(f"Dates: {df['date'].min().date()} -> {df['date'].max().date()}")
    print(f"Missing target values: {df[TARGET].isna().sum()}")
    print(df[TARGET].describe().round(2))
    return df


# ----------------------------- Step 2: features -----------------------------

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    step("STEP 2: Feature engineering")
    df = df.copy()

    # Extra calendar features
    df["day_of_month"] = df["date"].dt.day
    df["day_of_year"] = df["date"].dt.dayofyear
    df["is_month_start"] = df["date"].dt.is_month_start.astype(int)
    df["is_month_end"] = df["date"].dt.is_month_end.astype(int)
    # Cyclical encodings help with wrap-around (Sunday->Monday, Dec->Jan)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    # Ratio features that describe short-term trend (only past information)
    df["trend_7_28"] = df["rolling_mean_7"] / df["rolling_mean_28"].replace(0, np.nan)
    df["lag_1_vs_lag_7"] = df["lag_1"] / df["lag_7"].replace(0, np.nan)

    # Interaction: price relative to the item's usual price
    df["price_rel"] = df["price_dzd"] / df.groupby("menu_item")["price_dzd"].transform("median")

    # Categorical dtype lets XGBoost split on categories natively
    for col in CATEGORICAL_COLS:
        df[col] = df[col].astype("category")

    features = [c for c in df.columns if c not in EXCLUDE_COLS]
    # Safety net: make sure no leakage column slipped in
    assert not set(features) & set(LEAKAGE_COLS + ["planned_capacity", TARGET])

    print(f"{len(features)} input features:")
    print(", ".join(features))
    return df, features


# ----------------------------- Step 3: split -----------------------------

def split_data(df: pd.DataFrame):
    step("STEP 3: Chronological split")
    train = df[df["date"] <= TRAIN_END]
    valid = df[(df["date"] > TRAIN_END) & (df["date"] <= VALID_END)]
    test = df[df["date"] > VALID_END]
    for name, part in [("train", train), ("valid", valid), ("test", test)]:
        print(f"{name:5s}: {len(part):>7,} rows | "
              f"{part['date'].min().date()} -> {part['date'].max().date()}")
    return train, valid, test


# ----------------------------- Metrics -----------------------------

def metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "WMAPE_%": float(100 * np.sum(np.abs(err)) / np.sum(y_true)),  # robust to small values
        "Bias": float(np.mean(err)),                                   # >0 = over-forecast (waste)
    }


def print_metrics(name: str, m: dict) -> None:
    print(f"{name:32s} MAE={m['MAE']:.2f}  RMSE={m['RMSE']:.2f}  "
          f"WMAPE={m['WMAPE_%']:.2f}%  Bias={m['Bias']:+.2f}")


# ----------------------------- Step 4: baselines -----------------------------

def run_baselines(test: pd.DataFrame) -> dict:
    step("STEP 4: Baselines (the XGBoost model must beat these)")
    results = {}
    mask = test["lag_7"].notna() & test["rolling_mean_28"].notna()
    t = test[mask]
    results["naive_lag_7"] = metrics(t[TARGET], t["lag_7"])
    results["rolling_mean_28"] = metrics(t[TARGET], t["rolling_mean_28"])
    for k, v in results.items():
        print_metrics(k, v)
    return results


# ----------------------------- Step 5: hyper-parameter search -----------------------------

def time_series_folds(train_valid: pd.DataFrame, n_folds: int = 3, fold_days: int = 60):
    """Expanding-window folds: train on the past, validate on the next block."""
    last_date = train_valid["date"].max()
    folds = []
    for i in range(n_folds, 0, -1):
        val_end = last_date - pd.Timedelta(days=(i - 1) * fold_days)
        val_start = val_end - pd.Timedelta(days=fold_days - 1)
        tr_idx = train_valid.index[train_valid["date"] < val_start]
        va_idx = train_valid.index[(train_valid["date"] >= val_start) & (train_valid["date"] <= val_end)]
        folds.append((tr_idx, va_idx))
    return folds


def hyperparameter_search(train: pd.DataFrame, valid: pd.DataFrame, features: list[str]) -> dict:
    step("STEP 5: Hyper-parameter search (time-series cross-validation)")
    tv = pd.concat([train, valid]).reset_index(drop=True)
    folds = time_series_folds(tv)

    space = {
        "max_depth": [3, 4, 5, 6, 8],
        "learning_rate": [0.03, 0.05, 0.08, 0.1],
        "min_child_weight": [1, 3, 5, 10],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "reg_lambda": [0.5, 1.0, 5.0, 10.0],
        "reg_alpha": [0.0, 0.1, 1.0],
        "gamma": [0.0, 0.1, 0.5],
    }
    best_params, best_score = None, np.inf

    for i, params in enumerate(ParameterSampler(space, n_iter=N_SEARCH_ITER, random_state=SEED), 1):
        fold_scores = []
        for tr_idx, va_idx in folds:
            model = xgb.XGBRegressor(
                objective="count:poisson",   # demand is a non-negative count
                n_estimators=1500,
                early_stopping_rounds=50,
                eval_metric="mae",
                tree_method="hist",
                enable_categorical=True,
                random_state=SEED,
                n_jobs=-1,
                **params,
            )
            model.fit(
                tv.loc[tr_idx, features], tv.loc[tr_idx, TARGET],
                eval_set=[(tv.loc[va_idx, features], tv.loc[va_idx, TARGET])],
                verbose=False,
            )
            fold_scores.append(model.best_score)
        score = float(np.mean(fold_scores))
        flag = ""
        if score < best_score:
            best_score, best_params, flag = score, params, "  <-- best"
        print(f"[{i:02d}/{N_SEARCH_ITER}] CV MAE={score:.3f}{flag}")

    print(f"\nBest CV MAE: {best_score:.3f}")
    print("Best params:", best_params)
    return best_params


# ----------------------------- Step 6: final model -----------------------------

def train_final_model(train, valid, features, params) -> xgb.XGBRegressor:
    step("STEP 6: Train final point-forecast model")
    model = xgb.XGBRegressor(
        objective="count:poisson",
        n_estimators=3000,
        early_stopping_rounds=100,
        eval_metric="mae",
        tree_method="hist",
        enable_categorical=True,
        random_state=SEED,
        n_jobs=-1,
        **params,
    )
    model.fit(
        train[features], train[TARGET],
        eval_set=[(train[features], train[TARGET]), (valid[features], valid[TARGET])],
        verbose=200,
    )
    print(f"Best iteration: {model.best_iteration}")
    return model


# ----------------------------- Step 7: evaluation -----------------------------

def evaluate(model, test, features, baselines) -> tuple[pd.DataFrame, dict]:
    step("STEP 7: Evaluation on the held-out test set (test period)")
    test = test.copy()
    test["pred"] = model.predict(test[features])

    # --- Item level
    item_m = metrics(test[TARGET], test["pred"])
    print("Item level (date x center x service x menu item):")
    print_metrics("XGBoost", item_m)
    print_metrics("Baseline naive_lag_7", baselines["naive_lag_7"])

    # --- Service level: sum menu items (this is what the manager actually plans)
    svc = (test.groupby(["date", "center_id", "service"], observed=True)
               .agg(actual=(TARGET, "sum"), pred=("pred", "sum"),
                    naive=("lag_7", "sum"))
               .reset_index())
    svc_m = metrics(svc["actual"], svc["pred"])
    svc_naive = metrics(svc["actual"], svc["naive"])
    print("\nService level (sum of menu items per date x center x service):")
    print_metrics("XGBoost", svc_m)
    print_metrics("Baseline naive_lag_7", svc_naive)

    # --- Per-service and per-center breakdown
    print("\nWMAPE by service (service-level totals):")
    for s, g in svc.groupby("service", observed=True):
        print(f"  {s:10s} {metrics(g['actual'], g['pred'])['WMAPE_%']:.2f}%")
    print("WMAPE by center (service-level totals):")
    for c, g in svc.groupby("center_id", observed=True):
        print(f"  {c:10s} {metrics(g['actual'], g['pred'])['WMAPE_%']:.2f}%")

    results = {"item_level": item_m, "service_level": svc_m,
               "service_level_naive_lag_7": svc_naive, "baselines_item_level": baselines}
    return test, results



# ----------------------------- Service-level interval helpers -----------------------------

def aggregate_service(frame: pd.DataFrame, pred, lo, hi) -> pd.DataFrame:
    """Sum item-level values to one row per date x center x service."""
    tmp = frame[["date", "center_id", "service", TARGET]].copy()
    tmp["pred"], tmp["lo"], tmp["hi"] = np.asarray(pred), np.asarray(lo), np.asarray(hi)
    return (tmp.groupby(["date", "center_id", "service"], observed=True)
               .agg(actual=(TARGET, "sum"), pred=("pred", "sum"),
                    lo=("lo", "sum"), hi=("hi", "sum"))
               .reset_index())


def apply_service_scale(svc: pd.DataFrame, k: float) -> pd.DataFrame:
    """Rescale summed bounds around the point forecast.
    k < 1 shrinks the interval, k > 1 widens it."""
    out = svc.copy()
    out["lo"] = np.maximum(0, out["pred"] - k * (out["pred"] - out["lo"]))
    out["hi"] = out["pred"] + k * (out["hi"] - out["pred"])
    return out


def fit_service_scale(svc_valid: pd.DataFrame, target_cov: float) -> float:
    """Conformal-style scale factor k.
    Summing item-level 10th/90th percentiles over-covers (items are not all
    wrong in the same direction on the same day). We find the k that gives the
    target coverage on validation data."""
    eps = 1e-6
    down = np.maximum(svc_valid["pred"] - svc_valid["lo"], eps)
    up = np.maximum(svc_valid["hi"] - svc_valid["pred"], eps)
    y, p = svc_valid["actual"].to_numpy(), svc_valid["pred"].to_numpy()
    # smallest k that would have covered each observation
    scores = np.where(y < p, (p - y) / down, (y - p) / up)
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * target_cov) / n)
    return float(np.quantile(scores, level))

# ----------------------------- Step 8: prediction intervals -----------------------------

def train_quantile_model(train, valid, features, params, alpha: float) -> xgb.XGBRegressor:
    q_params = {k: v for k, v in params.items()}
    model = xgb.XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=alpha,
        n_estimators=2000,
        early_stopping_rounds=100,
        tree_method="hist",
        enable_categorical=True,
        random_state=SEED,
        n_jobs=-1,
        **q_params,
    )
    model.fit(train[features], train[TARGET],
              eval_set=[(valid[features], valid[TARGET])], verbose=False)
    return model


def prediction_intervals(train, valid, test, features, params, point_model):
    step("STEP 8: Prediction intervals (80 %)")

    # 8a. Quantile regression models (need xgboost >= 2.0)
    print(f"Training quantile models for q={LOWER_Q} and q={UPPER_Q} ...")
    q_low = train_quantile_model(train, valid, features, params, LOWER_Q)
    q_high = train_quantile_model(train, valid, features, params, UPPER_Q)

    # 8b. Conformal calibration on the validation set.
    # Raw quantile models are usually a bit too narrow/wide. We measure how far
    # the true values fall outside the raw interval on VALIDATION data and widen
    # (or shrink) the interval so that it reaches the desired coverage.
    target_cov = UPPER_Q - LOWER_Q
    lo_v = q_low.predict(valid[features])
    hi_v = q_high.predict(valid[features])
    lo_v, hi_v = np.minimum(lo_v, hi_v), np.maximum(lo_v, hi_v)
    y_v = valid[TARGET].to_numpy()
    scores = np.maximum(lo_v - y_v, y_v - hi_v)          # >0 means outside the interval
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * target_cov) / n)
    correction = float(np.quantile(scores, level))
    print(f"Conformal correction: {correction:+.2f} meals")

    def make_interval(frame):
        lo = q_low.predict(frame[features])
        hi = q_high.predict(frame[features])
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        return np.maximum(0, lo - correction), hi + correction

    lo_t, hi_t = make_interval(test)
    y_t = test[TARGET].to_numpy()
    raw_lo = np.minimum(q_low.predict(test[features]), q_high.predict(test[features]))
    raw_hi = np.maximum(q_low.predict(test[features]), q_high.predict(test[features]))

    raw_cov = float(np.mean((y_t >= raw_lo) & (y_t <= raw_hi)))
    cal_cov = float(np.mean((y_t >= lo_t) & (y_t <= hi_t)))
    print(f"Target coverage : {target_cov:.0%}")
    print(f"Raw quantile    : {raw_cov:.1%}")
    print(f"Calibrated      : {cal_cov:.1%}  | mean width = {np.mean(hi_t - lo_t):.1f} meals")

    test = test.copy()
    test["pred_lower"] = lo_t
    test["pred_upper"] = hi_t
    # Make sure the point forecast sits inside the interval
    test["pred_lower"] = np.minimum(test["pred_lower"], test["pred"])
    test["pred_upper"] = np.maximum(test["pred_upper"], test["pred"])

    info = {"raw_coverage": raw_cov, "calibrated_coverage": cal_cov,
            "conformal_correction": correction, "mean_width": float(np.mean(hi_t - lo_t))}

    # 8c. SERVICE-LEVEL calibration (what the manager actually uses)
    lo_val, hi_val = make_interval(valid)
    svc_valid = aggregate_service(valid, point_model.predict(valid[features]), lo_val, hi_val)
    svc_test_raw = aggregate_service(test, test["pred"], test["pred_lower"], test["pred_upper"])
    k = fit_service_scale(svc_valid, target_cov)
    svc_test = apply_service_scale(svc_test_raw, k)

    def cov(d):
        return float(np.mean((d["actual"] >= d["lo"]) & (d["actual"] <= d["hi"])))
    print(f"\nService level (sum of item bounds): coverage {cov(svc_test_raw):.1%}, "
          f"mean width {np.mean(svc_test_raw['hi'] - svc_test_raw['lo']):.1f}")
    print(f"Service-level scale factor k = {k:.3f}")
    print(f"Service level (calibrated)        : coverage {cov(svc_test):.1%}, "
          f"mean width {np.mean(svc_test['hi'] - svc_test['lo']):.1f}")
    info.update({"service_scale_k": k,
                 "service_coverage_before": cov(svc_test_raw),
                 "service_coverage_after": cov(svc_test),
                 "service_mean_width_before": float(np.mean(svc_test_raw["hi"] - svc_test_raw["lo"])),
                 "service_mean_width_after": float(np.mean(svc_test["hi"] - svc_test["lo"]))})
    return test, q_low, q_high, correction, info


# ----------------------------- Step 9: importance + plots -----------------------------

def explain_and_plot(model, test, features, service_k: float) -> None:
    step("STEP 9: Feature importance and plots")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    imp = (pd.Series(model.get_booster().get_score(importance_type="gain"))
             .reindex(features).fillna(0).sort_values(ascending=False))
    imp.to_csv(OUT_DIR / "feature_importance.csv", header=["gain"])
    print(imp.head(15).round(1).to_string())

    # Feature importance
    fig, ax = plt.subplots(figsize=(8, 6))
    imp.head(20)[::-1].plot.barh(ax=ax, color="#2a6f97")
    ax.set_title("XGBoost feature importance (gain)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "feature_importance.png", dpi=140)
    plt.close(fig)

    # Service-level forecast with interval for one center
    svc = apply_service_scale(
        aggregate_service(test, test["pred"], test["pred_lower"], test["pred_upper"]), service_k)
    center = "C02"
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for ax, service in zip(axes, ["breakfast", "lunch", "dinner"]):
        g = svc[(svc["center_id"] == center) & (svc["service"] == service)].tail(60)
        ax.fill_between(g["date"], g["lo"], g["hi"], alpha=0.25, color="#2a6f97", label="80% interval")
        ax.plot(g["date"], g["pred"], color="#2a6f97", label="Predicted")
        ax.plot(g["date"], g["actual"], color="#d62828", lw=1, marker="o", ms=3, label="Actual")
        ax.set_title(f"{center} - {service}")
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("Last 60 test days: predicted vs actual demand")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "forecast_vs_actual.png", dpi=140)
    plt.close(fig)

    # Predicted vs actual scatter
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(test[TARGET], test["pred"], s=4, alpha=0.3)
    lim = [0, max(test[TARGET].max(), test["pred"].max())]
    ax.plot(lim, lim, "r--")
    ax.set_xlabel("Actual"); ax.set_ylabel("Predicted"); ax.set_title("Test set (item level)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pred_vs_actual_scatter.png", dpi=140)
    plt.close(fig)
    print(f"Plots saved to {OUT_DIR}/")


# ----------------------------- Step 10: save -----------------------------

def save_artifacts(model, q_low, q_high, correction, service_k, features, test, results, params) -> None:
    step("STEP 10: Save model and predictions")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    model.save_model(OUT_DIR / "xgb_point_model.json")
    q_low.save_model(OUT_DIR / "xgb_q_low.json")
    q_high.save_model(OUT_DIR / "xgb_q_high.json")

    # Category levels are needed to rebuild identical categorical dtypes at inference time
    categories = {c: list(test[c].cat.categories) for c in CATEGORICAL_COLS}
    joblib.dump(
        {"features": features, "categories": categories,
         "conformal_correction": correction, "service_scale_k": service_k,
         "lower_q": LOWER_Q, "upper_q": UPPER_Q},
        OUT_DIR / "model_config.joblib",
    )

    cols = ["date", "center_id", "service", "menu_item", TARGET, "pred", "pred_lower", "pred_upper"]
    out = test[cols].rename(columns={TARGET: "actual"}).copy()
    out[["pred", "pred_lower", "pred_upper"]] = out[["pred", "pred_lower", "pred_upper"]].round(1)
    out.to_csv(OUT_DIR / "test_predictions_item_level.csv", index=False)

    svc = apply_service_scale(
        aggregate_service(test, test["pred"], test["pred_lower"], test["pred_upper"]), service_k)
    svc = svc.rename(columns={"lo": "pred_lower", "hi": "pred_upper"}).round(1)
    svc.to_csv(OUT_DIR / "test_predictions_service_level.csv", index=False)

    with open(OUT_DIR / "metrics.json", "w") as f:
        json.dump({"metrics": results, "best_params": params}, f, indent=2, default=str)
    print(f"Saved model, config, predictions and metrics to {OUT_DIR}/")


# ----------------------------- Inference helper -----------------------------

def predict_new(frame: pd.DataFrame, model_dir: Path = OUT_DIR) -> pd.DataFrame:
    """
    Forecast for new rows. `frame` must contain the same engineered feature
    columns as training (calendar, weather forecast, price, promotion, and lag
    features computed ONLY from past demand).
    """
    cfg = joblib.load(model_dir / "model_config.joblib")
    point = xgb.XGBRegressor(); point.load_model(model_dir / "xgb_point_model.json")
    low = xgb.XGBRegressor(); low.load_model(model_dir / "xgb_q_low.json")
    high = xgb.XGBRegressor(); high.load_model(model_dir / "xgb_q_high.json")

    X = frame.copy()
    for col, cats in cfg["categories"].items():
        X[col] = pd.Categorical(X[col], categories=cats)
    X = X[cfg["features"]]

    out = frame.copy()
    out["pred"] = point.predict(X)
    lo, hi = low.predict(X), high.predict(X)
    corr = cfg["conformal_correction"]
    out["pred_lower"] = np.minimum(np.maximum(0, np.minimum(lo, hi) - corr), out["pred"])
    out["pred_upper"] = np.maximum(np.maximum(lo, hi) + corr, out["pred"])
    return out


def predict_service(frame: pd.DataFrame, model_dir: Path = OUT_DIR) -> pd.DataFrame:
    """Service-level forecast (breakfast / lunch / dinner totals) with calibrated interval."""
    cfg = joblib.load(model_dir / "model_config.joblib")
    items = predict_new(frame, model_dir)
    items[TARGET] = items[TARGET] if TARGET in items else np.nan
    svc = aggregate_service(items, items["pred"], items["pred_lower"], items["pred_upper"])
    svc = apply_service_scale(svc, cfg["service_scale_k"])
    return svc.rename(columns={"lo": "pred_lower", "hi": "pred_upper"})


# ----------------------------- Main -----------------------------

def main() -> None:
    df = load_data()
    df, features = engineer_features(df)
    train, valid, test = split_data(df)

    baselines = run_baselines(test)
    params = hyperparameter_search(train, valid, features)
    model = train_final_model(train, valid, features, params)
    test, results = evaluate(model, test, features, baselines)
    test, q_low, q_high, correction, interval_info = prediction_intervals(
        train, valid, test, features, params, model
    )
    results["intervals"] = interval_info
    service_k = interval_info["service_scale_k"]
    explain_and_plot(model, test, features, service_k)
    save_artifacts(model, q_low, q_high, correction, service_k, features, test, results, params)

    step("DONE")


if __name__ == "__main__":
    main()