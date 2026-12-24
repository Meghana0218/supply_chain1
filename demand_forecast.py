

import pandas as pd
from xgboost import XGBRegressor

from data_preprocessing import load_clean_data
from feature_engineering import FORECAST_DAYS, build_demand_features

FEATURES = ["Average_7_Days", "Average_28_Days", "Promotion_Flag", "Weekday"]
TEST_WEEKS = 5


def prepare_inputs(rows):

    inputs = rows[FEATURES].copy()
    inputs["Weekday"] = inputs["Weekday"].astype("category")
    return inputs


def train_model(training):

    model = XGBRegressor(
        n_estimators=100, max_depth=3, learning_rate=0.05, enable_categorical=True
    )
    model.fit(prepare_inputs(training), training["Actual_Orders"])
    return model


def test_model(training):

    last_date = training["Target_Date"].max()

    results = []
    for weeks_back in range(1, TEST_WEEKS + 1):
        forecast_date = last_date - pd.Timedelta(days=FORECAST_DAYS * weeks_back)
        known = training[training["Target_Date"] <= forecast_date]
        test_week = training[training["Date"] == forecast_date].copy()

        test_week["Forecast"] = train_model(known).predict(prepare_inputs(test_week))
        results.append(test_week)
    return pd.concat(results, ignore_index=True)


def find_weekly_range(results):

    weekly = results.groupby(["Product_ID", "Warehouse_ID", "Date"])[["Actual_Orders", "Forecast"]].sum()
    errors = weekly["Actual_Orders"] - weekly["Forecast"]
    return errors.quantile(0.1), errors.quantile(0.9)


def forecast_demand(demand):

    training, future = build_demand_features(demand)

    daily = future.copy()
    daily["Forecast"] = train_model(training).predict(prepare_inputs(future))

    low_error, high_error = find_weekly_range(test_model(training))
    weekly = daily.groupby(["Product_ID", "Warehouse_ID"], as_index=False)["Forecast"].sum()
    weekly["Low"] = weekly["Forecast"] + low_error
    weekly["High"] = weekly["Forecast"] + high_error
    return daily, weekly


if __name__ == "__main__":
    demand, deliveries, documents = load_clean_data()
    training, future = build_demand_features(demand)

    results = test_model(training)
    model_error = (results["Actual_Orders"] - results["Forecast"]).abs().mean()
    average_error = (results["Actual_Orders"] - results["Average_7_Days"]).abs().mean()
    print(f"Average error per day over the last {TEST_WEEKS} weeks:")
    print(f"  XGBoost: {model_error:.2f} units")
    print(f"  7-day average: {average_error:.2f} units")

    daily, weekly = forecast_demand(demand)
    print("\nForecast orders for the next 7 days:")
    print(weekly.round(0).to_string(index=False))
