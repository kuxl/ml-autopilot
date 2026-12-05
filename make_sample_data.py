"""Creates the two built-in sample datasets.

classification_credit_default.csv : 1,000 customers, predict loan default (Yes / No)
regression_house_prices.csv       : 1,200 houses, predict sale price (a number)

Run:  python make_sample_data.py
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path(__file__).parent / "data"
OUT.mkdir(exist_ok=True)


def credit_default():
    rng = np.random.default_rng(42)
    n = 1000
    df = pd.DataFrame({
        "age": rng.integers(21, 60, n),
        "gender": rng.choice(["Male", "Female"], n),
        "income": rng.normal(70000, 25000, n).clip(20000, 150000).round(-2),
    })
    df["loan_amount"] = (df["income"] * rng.uniform(0.05, 0.3, n)).round(-2)
    df["credit_score"] = rng.normal(650, 80, n).clip(300, 850).astype(int)
    df["employment_years"] = np.minimum(rng.integers(0, 30, n), df["age"] - 18)
    df["num_credit_lines"] = rng.integers(1, 10, n)
    df["debt_to_income"] = rng.uniform(0.05, 0.6, n).round(2)
    df["education"] = rng.choice(["High School", "Graduate", "Postgraduate"], n)
    df["marital_status"] = rng.choice(["Single", "Married"], n)
    df["home_ownership"] = rng.choice(["Rent", "Own", "Mortgage"], n)

    risk = (-(df["credit_score"] - 650) / 80 + 3 * df["debt_to_income"]
            + 3 * df["loan_amount"] / df["income"] + rng.normal(0, 0.7, n))
    df["default"] = np.where(risk > np.percentile(risk, 72.5), "Yes", "No")

    # a few gaps so the cleaning step has real work to do
    df.loc[df.sample(30, random_state=1).index, "income"] = np.nan
    df.loc[df.sample(30, random_state=2).index, "credit_score"] = np.nan
    df.loc[df.sample(20, random_state=3).index, "education"] = None
    df.to_csv(OUT / "classification_credit_default.csv", index=False)
    return df


def house_prices():
    rng = np.random.default_rng(7)
    n = 1200
    city = rng.choice(["Hyderabad", "Bengaluru", "Pune", "Chennai"], n, p=[0.3, 0.3, 0.2, 0.2])
    city_factor = pd.Series(city).map({"Hyderabad": 1.0, "Bengaluru": 1.15, "Pune": 0.9, "Chennai": 0.95}).to_numpy()
    area = rng.normal(1500, 450, n).clip(500, 3500).round(0)
    bedrooms = np.clip((area / 550 + rng.normal(0, 0.6, n)).round(), 1, 6).astype(int)
    bathrooms = np.clip(bedrooms - rng.integers(0, 2, n), 1, 5)
    age = rng.integers(0, 35, n)
    floor = rng.integers(0, 20, n)
    metro = np.round(rng.gamma(2.0, 2.0, n).clip(0.2, 18), 1)
    parking = rng.integers(0, 3, n)
    furnishing = rng.choice(["Unfurnished", "Semi-furnished", "Furnished"], n, p=[0.35, 0.4, 0.25])
    furn_bonus = pd.Series(furnishing).map({"Unfurnished": 0, "Semi-furnished": 4, "Furnished": 9}).to_numpy()

    price = (area * 0.052 * city_factor + bedrooms * 4.5 + bathrooms * 3.0 - age * 0.9
             + floor * 0.6 - metro * 1.8 + parking * 5 + furn_bonus
             + 0.00000975 * area ** 2 + rng.normal(0, 6, n) + 20)
    df = pd.DataFrame({
        "city": city, "area_sqft": area, "bedrooms": bedrooms, "bathrooms": bathrooms,
        "age_years": age, "floor": floor, "metro_distance_km": metro,
        "parking_spots": parking, "furnishing": furnishing,
        "price_lakhs": price.round(1),
    })
    df.loc[df.sample(40, random_state=11).index, "metro_distance_km"] = np.nan
    df.loc[df.sample(25, random_state=12).index, "furnishing"] = None
    df.to_csv(OUT / "regression_house_prices.csv", index=False)
    return df


if __name__ == "__main__":
    c, h = credit_default(), house_prices()
    print("classification", c.shape, c["default"].value_counts(normalize=True).round(3).to_dict())
    print("regression", h.shape, h["price_lakhs"].describe().round(1).to_dict())
