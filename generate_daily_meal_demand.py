"""
DailyCater: synthetic daily meal-demand dataset generator
=========================================================
Creates a reproducible, Algeria-inspired cafeteria demand dataset.

Outputs:
  data/daily_meal_demand.csv
  data/daily_meal_demand_dictionary.csv
  data/daily_meal_demand_metadata.json

IMPORTANT:
- This is synthetic data, not real restaurant observations.
- Target: demand_meals
- Forecast grain: one row per date x center x service x menu item.
- To forecast total meals for a service, sum predictions across menu_item
  for the same date, center_id and service.
- Do NOT use post-outcome columns (meals_served, unmet_demand, leftover_meals)
  as model input features. They are included only for operational analysis.
"""

from __future__ import annotations

import json
from pathlib import Path
from datetime import date
import numpy as np
import pandas as pd


# ----------------------------- Configuration -----------------------------

SEED = 42
START_DATE = "2023-01-01"
END_DATE = "2026-12-05"  # inclusive: last known day = yesterday (today is 2026-12-06)
OUTPUT_DIR = Path("data")

CENTERS = [
    {"center_id": "C01", "city": "Guelma", "center_type": "university", "size_index": 1.00, "area_index": 1.00},
    {"center_id": "C02", "city": "Constantine", "center_type": "university", "size_index": 1.25, "area_index": 1.15},
    {"center_id": "C03", "city": "Annaba", "center_type": "business", "size_index": 0.90, "area_index": 0.95},
    {"center_id": "C04", "city": "Skikda", "center_type": "university", "size_index": 0.80, "area_index": 0.85},
    {"center_id": "C05", "city": "Algiers", "center_type": "business", "size_index": 1.45, "area_index": 1.30},
    {"center_id": "C06", "city": "Setif", "center_type": "university", "size_index": 1.10, "area_index": 1.05},
]

# Each service has three menu groups. Their demand is predicted separately,
# then can be summed to obtain the service-level total.
MENU = {
    "breakfast": [
        {"menu_item": "B01", "category": "hot_breakfast", "base_demand": 34, "price": 180, "popularity": 1.00},
        {"menu_item": "B02", "category": "sandwich",      "base_demand": 27, "price": 220, "popularity": 0.92},
        {"menu_item": "B03", "category": "pastry",        "base_demand": 22, "price": 150, "popularity": 0.85},
    ],
    "lunch": [
        {"menu_item": "L01", "category": "traditional",   "base_demand": 105, "price": 450, "popularity": 1.15},
        {"menu_item": "L02", "category": "pasta_rice",    "base_demand": 82,  "price": 400, "popularity": 1.00},
        {"menu_item": "L03", "category": "vegetarian",    "base_demand": 38,  "price": 350, "popularity": 0.82},
    ],
    "dinner": [
        {"menu_item": "D01", "category": "traditional",   "base_demand": 55, "price": 420, "popularity": 1.05},
        {"menu_item": "D02", "category": "sandwich",      "base_demand": 43, "price": 250, "popularity": 0.95},
        {"menu_item": "D03", "category": "light_meal",    "base_demand": 31, "price": 300, "popularity": 0.85},
    ],
}

SERVICE_MULTIPLIER = {"breakfast": 1.00, "lunch": 1.00, "dinner": 1.00}

# Approximate Ramadan windows for simulation only (dates vary by lunar calendar).
RAMADAN_WINDOWS = [
    ("2023-03-23", "2023-04-20"),
    ("2024-03-11", "2024-04-09"),
    ("2025-03-01", "2025-03-29"),
    ("2026-02-18", "2026-03-19"),
]

# Fixed-date Algerian public/national holidays used for a synthetic calendar.
FIXED_HOLIDAYS = {
    (1, 1): "new_year",
    (5, 1): "labour_day",
    (7, 5): "independence_day",
    (11, 1): "revolution_day",
}


# ----------------------------- Helper functions -----------------------------

def in_date_windows(day: date, windows: list[tuple[str, str]]) -> bool:
    return any(pd.Timestamp(start).date() <= day <= pd.Timestamp(end).date()
               for start, end in windows)


def calendar_features(day: date) -> dict:
    # Algeria's usual weekend is Friday/Saturday.
    is_weekend = day.weekday() in (4, 5)
    holiday_name = FIXED_HOLIDAYS.get((day.month, day.day), "none")
    is_ramadan = in_date_windows(day, RAMADAN_WINDOWS)

    # Simplified university calendar: teaching year Sep-Jun, summer break Jul-Aug.
    is_summer_break = day.month in (7, 8)
    is_academic_period = (day.month >= 9 or day.month <= 6) and not is_summer_break

    # Synthetic exam periods; these are scenario assumptions, not official dates.
    is_exam_period = (
        (day.month in (1, 5, 6) and day.day <= 25)
    )

    return {
        "day_of_week": day.weekday(),  # Monday=0 ... Sunday=6
        "day_name": day.strftime("%A"),
        "month": day.month,
        "week_of_year": int(day.isocalendar().week),
        "is_weekend": int(is_weekend),
        "is_public_holiday": int(holiday_name != "none"),
        "holiday_name": holiday_name,
        "is_ramadan": int(is_ramadan),
        "is_summer_break": int(is_summer_break),
        "is_academic_period": int(is_academic_period),
        "is_exam_period": int(is_exam_period),
    }


def make_daily_context(rng: np.random.Generator, dates: pd.DatetimeIndex) -> dict:
    """Generate date-level weather and event context shared across centers."""
    context = {}
    # Seasonal temperature pattern, with smooth daily noise.
    for ts in dates:
        day = ts.date()
        doy = ts.dayofyear
        seasonal_temp = 18 + 11 * np.sin(2 * np.pi * (doy - 100) / 365.25)
        temp = float(np.clip(seasonal_temp + rng.normal(0, 3.2), 2, 43))
        rain_probability = 0.30 if ts.month in (11, 12, 1, 2, 3) else 0.10
        is_rainy = int(rng.random() < rain_probability)
        rain_mm = float(max(0, rng.gamma(1.8, 5.0) if is_rainy else 0))
        weather = "rainy" if rain_mm >= 5 else ("light_rain" if rain_mm > 0 else "clear")
        event = int(rng.random() < 0.025)
        context[day] = {
            "temperature_c": round(temp, 1),
            "rainfall_mm": round(rain_mm, 1),
            "weather": weather,
            "is_special_event": event,
        }
    return context


# ----------------------------- Dataset generation -----------------------------

def generate_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    dates = pd.date_range(START_DATE, END_DATE, freq="D")
    daily_context = make_daily_context(rng, dates)

    rows = []

    # Persistent center-level differences and center/date random effects.
    center_effects = {
        c["center_id"]: rng.normal(0, 0.055) for c in CENTERS
    }
    center_previous_shock = {c["center_id"]: 0.0 for c in CENTERS}

    # Menu-item-specific persistent effects.
    menu_effects = {
        item["menu_item"]: rng.normal(0, 0.04)
        for service_items in MENU.values()
        for item in service_items
    }

    for ts in dates:
        day = ts.date()
        cal = calendar_features(day)
        wx = daily_context[day]

        # Shared demand shock introduces realistic correlation across a date.
        date_shock = rng.normal(0, 0.035)

        for center in CENTERS:
            center_id = center["center_id"]

            # Autocorrelated center shock: busy/quiet periods can persist.
            center_previous_shock[center_id] = (
                0.72 * center_previous_shock[center_id] + rng.normal(0, 0.035)
            )
            center_shock = center_previous_shock[center_id]

            for service, items in MENU.items():
                for item in items:
                    base = item["base_demand"] * center["size_index"]
                    base *= SERVICE_MULTIPLIER[service]

                    # Weekly patterns differ by service.
                    weekday_effects = {
                        "breakfast": [1.02, 1.00, 1.00, 1.00, 0.62, 0.48, 0.95],
                        "lunch":     [1.08, 1.06, 1.05, 1.04, 0.55, 0.38, 0.92],
                        "dinner":    [0.98, 1.00, 1.02, 1.04, 0.72, 0.62, 1.05],
                    }
                    weekday_factor = weekday_effects[service][day.weekday()]

                    # University centers are much quieter during summer break.
                    academic_factor = 1.0
                    if center["center_type"] == "university":
                        academic_factor = 0.42 if cal["is_summer_break"] else 1.0
                        if cal["is_exam_period"]:
                            academic_factor *= 0.88

                    # Holidays and Ramadan affect service patterns differently.
                    holiday_factor = 0.58 if cal["is_public_holiday"] else 1.0
                    if cal["is_ramadan"]:
                        if service == "breakfast":
                            ramadan_factor = 0.28
                        elif service == "lunch":
                            ramadan_factor = 0.18
                        else:
                            ramadan_factor = 1.48
                    else:
                        ramadan_factor = 1.0

                    # Weather effect: modest, service-dependent and non-deterministic.
                    if service == "lunch":
                        weather_factor = 1.0 - 0.0018 * max(wx["temperature_c"] - 30, 0)
                        weather_factor *= 0.96 if wx["rainfall_mm"] >= 5 else 1.0
                    elif service == "dinner":
                        weather_factor = 1.0 + 0.0015 * max(wx["temperature_c"] - 28, 0)
                        weather_factor *= 0.97 if wx["rainfall_mm"] >= 5 else 1.0
                    else:
                        weather_factor = 0.98 if wx["rainfall_mm"] >= 5 else 1.0

                    # Promotions and menu price are known before the service.
                    promotion = int(rng.random() < 0.12)
                    price_noise = rng.normal(0, 0.025)
                    price = item["price"] * (0.90 if promotion else 1.0)
                    price *= (1 + price_noise)
                    price = round(max(50, price), 0)
                    price_ratio = price / item["price"]
                    price_elasticity = 0.75
                    price_factor = price_ratio ** (-price_elasticity)
                    promotion_factor = 1.12 if promotion else 1.0

                    featured = int(rng.random() < 0.16)
                    featured_factor = 1.10 if featured else 1.0

                    event_factor = 1.18 if wx["is_special_event"] else 1.0
                    popularity_factor = item["popularity"]
                    menu_noise = np.exp(menu_effects[item["menu_item"]])

                    # Latent expected demand; all factors are explainable.
                    expected = (
                        base * weekday_factor * academic_factor * holiday_factor
                        * ramadan_factor * weather_factor * price_factor
                        * promotion_factor * featured_factor * event_factor
                        * popularity_factor * menu_noise
                        * np.exp(center_effects[center_id] + center_shock + date_shock)
                    )

                    # Gamma-Poisson mixture creates realistic over-dispersion.
                    gamma_shape = 22.0
                    latent_rate = rng.gamma(shape=gamma_shape, scale=max(expected, 0.1) / gamma_shape)
                    demand = int(rng.poisson(latent_rate))
                    demand = max(0, demand)

                    # Planned preparation uses a noisy estimate, not the realized demand.
                    # It is an operational comparison field, NOT a model input.
                    planned_meals = max(0, int(round(expected * rng.normal(0.97, 0.08))))
                    meals_served = min(demand, planned_meals)
                    unmet_demand = max(0, demand - planned_meals)
                    leftover_meals = max(0, planned_meals - demand)

                    rows.append({
                        "date": day.isoformat(),
                        "center_id": center_id,
                        "city": center["city"],
                        "center_type": center["center_type"],
                        "center_size_index": center["size_index"],
                        "service": service,
                        "menu_item": item["menu_item"],
                        "meal_category": item["category"],
                        "day_of_week": cal["day_of_week"],
                        "day_name": cal["day_name"],
                        "month": cal["month"],
                        "week_of_year": cal["week_of_year"],
                        "is_weekend": cal["is_weekend"],
                        "is_public_holiday": cal["is_public_holiday"],
                        "holiday_name": cal["holiday_name"],
                        "is_ramadan": cal["is_ramadan"],
                        "is_summer_break": cal["is_summer_break"],
                        "is_academic_period": cal["is_academic_period"],
                        "is_exam_period": cal["is_exam_period"],
                        "temperature_c": wx["temperature_c"],
                        "rainfall_mm": wx["rainfall_mm"],
                        "weather": wx["weather"],
                        "is_special_event": wx["is_special_event"],
                        "price_dzd": int(price),
                        "promotion": promotion,
                        "homepage_featured": featured,
                        "menu_popularity_index": round(item["popularity"], 3),
                        "planned_capacity": planned_meals,
                        "demand_meals": demand,  # TARGET
                        "meals_served": meals_served,  # post-outcome; do not train on this
                        "unmet_demand": unmet_demand,  # post-outcome; do not train on this
                        "leftover_meals": leftover_meals,  # post-outcome; do not train on this
                    })

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "center_id", "service", "menu_item"]).reset_index(drop=True)

    # Add lag/rolling features strictly from earlier target values within each series.
    # These are useful for offline experiments. At prediction time, calculate them
    # using only historical records available before the forecast date.
    group_cols = ["center_id", "service", "menu_item"]
    df["lag_1"] = df.groupby(group_cols)["demand_meals"].shift(1)
    df["lag_7"] = df.groupby(group_cols)["demand_meals"].shift(7)
    df["lag_14"] = df.groupby(group_cols)["demand_meals"].shift(14)
    df["rolling_mean_7"] = (
        df.groupby(group_cols)["demand_meals"]
          .transform(lambda s: s.shift(1).rolling(7, min_periods=3).mean())
    )
    df["rolling_mean_28"] = (
        df.groupby(group_cols)["demand_meals"]
          .transform(lambda s: s.shift(1).rolling(28, min_periods=7).mean())
    )

    # Save readable dates.
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    return df


def write_dictionary(output_dir: Path) -> None:
    descriptions = [
        ("date", "Date of the meal service", "Input"),
        ("center_id", "Synthetic food-service center identifier", "Input"),
        ("city", "City assigned to the synthetic center", "Input"),
        ("center_type", "University or business cafeteria", "Input"),
        ("center_size_index", "Relative center size multiplier", "Input"),
        ("service", "Breakfast, lunch or dinner", "Input"),
        ("menu_item", "Synthetic menu item identifier", "Input"),
        ("meal_category", "Menu category", "Input"),
        ("day_of_week", "Day number: Monday=0 ... Sunday=6", "Input"),
        ("is_weekend", "Friday/Saturday weekend indicator", "Input"),
        ("is_public_holiday", "Fixed-date holiday indicator", "Input"),
        ("is_ramadan", "Approximate simulated Ramadan indicator", "Input"),
        ("is_summer_break", "July/August university summer break", "Input"),
        ("is_academic_period", "Simplified academic-period indicator", "Input"),
        ("is_exam_period", "Simulated exam-period indicator", "Input"),
        ("temperature_c", "Simulated daily temperature in Celsius", "Input"),
        ("rainfall_mm", "Simulated daily rainfall in millimeters", "Input"),
        ("weather", "Coarse simulated weather category", "Input"),
        ("is_special_event", "Simulated special-event indicator", "Input"),
        ("price_dzd", "Simulated menu price in Algerian dinars", "Input"),
        ("promotion", "Promotion indicator known before service", "Input"),
        ("homepage_featured", "Menu item featured indicator", "Input"),
        ("menu_popularity_index", "Assumed menu popularity factor", "Input"),
        ("planned_capacity", "Planned preparation quantity; operational field", "Operational; use cautiously"),
        ("demand_meals", "Number of meals demanded; prediction target", "TARGET"),
        ("meals_served", "Meals served after capacity constraint", "Post-outcome; leakage risk"),
        ("unmet_demand", "Demand not fulfilled due to insufficient preparation", "Post-outcome; leakage risk"),
        ("leftover_meals", "Prepared meals left over", "Post-outcome; leakage risk"),
        ("lag_1", "Previous day's target for same center/service/item", "Historical feature"),
        ("lag_7", "Target seven days earlier for same series", "Historical feature"),
        ("lag_14", "Target fourteen days earlier for same series", "Historical feature"),
        ("rolling_mean_7", "Mean of previous seven observations, shifted by one day", "Historical feature"),
        ("rolling_mean_28", "Mean of previous 28 observations, shifted by one day", "Historical feature"),
    ]
    pd.DataFrame(descriptions, columns=["column", "description", "recommended_use"]).to_csv(
        output_dir / "daily_meal_demand_dictionary.csv", index=False
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_dataset()
    csv_path = OUTPUT_DIR / "daily_meal_demand.csv"
    df.to_csv(csv_path, index=False)

    write_dictionary(OUTPUT_DIR)

    metadata = {
        "dataset_name": "DailyCater Synthetic Daily Meal Demand",
        "version": "1.0",
        "synthetic": True,
        "random_seed": SEED,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "number_of_rows": int(len(df)),
        "number_of_centers": int(df["center_id"].nunique()),
        "services": sorted(df["service"].unique().tolist()),
        "target": "demand_meals",
        "grain": "one row per date, center, service and menu item",
        "currency": "DZD",
        "weekend_definition": "Friday and Saturday",
        "important_warning": (
            "Synthetic educational data. It is not evidence of real-world model performance. "
            "Post-outcome columns must not be used as prediction features."
        ),
        "files": [
            "daily_meal_demand.csv",
            "daily_meal_demand_dictionary.csv",
            "daily_meal_demand_metadata.json",
        ],
    }
    with open(OUTPUT_DIR / "daily_meal_demand_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"Created: {csv_path}")
    print(f"Rows: {len(df):,}")
    print(f"Date range: {START_DATE} to {END_DATE}")
    print(f"Centers: {df['center_id'].nunique()}")
    print(f"Services: {', '.join(sorted(df['service'].unique()))}")
    print("\nPreview:")
    print(df.head(10).to_string(index=False))
    print("\nTarget summary:")
    print(df["demand_meals"].describe().round(2))


if __name__ == "__main__":
    main()