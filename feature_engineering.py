

import pandas as pd

from data_preprocessing import load_clean_data

FORECAST_DAYS = 7


ASSUMED_PROMOTION_DATES = ["2026-09-29"]


def add_average_orders(demand):

    demand = demand.sort_values(["Product_ID", "Warehouse_ID", "Date"]).copy()
    orders = demand.groupby(["Product_ID", "Warehouse_ID"])["Customer_Orders"]


    demand["Average_7_Days"] = orders.transform(lambda x: x.rolling(7, min_periods=5).mean())
    demand["Average_28_Days"] = orders.transform(lambda x: x.rolling(28, min_periods=21).mean())
    return demand


def build_demand_features(demand):

    demand = add_average_orders(demand)
    by_pair = demand.groupby(["Product_ID", "Warehouse_ID"])
    columns = ["Product_ID", "Warehouse_ID", "Date", "Average_7_Days", "Average_28_Days"]

    tables = []
    for days_ahead in range(1, FORECAST_DAYS + 1):
        table = demand[columns].copy()
        table["Target_Date"] = table["Date"] + pd.Timedelta(days=days_ahead)
        table["Weekday"] = table["Target_Date"].dt.day_name()
        table["Promotion_Flag"] = by_pair["Promotion_Flag"].shift(-days_ahead)
        table["Actual_Orders"] = by_pair["Customer_Orders"].shift(-days_ahead)
        tables.append(table)
    features = pd.concat(tables, ignore_index=True)


    last_date = demand["Date"].max()
    future = features[features["Date"] == last_date].drop(columns="Actual_Orders")
    is_promotion = future["Target_Date"].isin(pd.to_datetime(ASSUMED_PROMOTION_DATES))
    future["Promotion_Flag"] = is_promotion.astype(int)

    training = features.dropna()

    return training.reset_index(drop=True), future.reset_index(drop=True)


def build_delivery_features(deliveries):
    arrived = deliveries.dropna(subset=["Actual_Delivery_Date"]).copy()
    arrived["Days_Late"] = (arrived["Actual_Delivery_Date"] - arrived["Promised_Date"]).dt.days
    arrived["Share_Delivered"] = arrived["Delivered_Units"] / arrived["Ordered_Units"]
    return arrived


if __name__ == "__main__":
    demand, deliveries, documents = load_clean_data()
    training, future = build_demand_features(demand)
    arrived = build_delivery_features(deliveries)

    print(f"Rows to learn from: {len(training)}")
    print(f"Rows to forecast: {len(future)}")
    print(f"  from {future['Target_Date'].min().date()} to {future['Target_Date'].max().date()}")
    print(f"Deliveries that have arrived: {len(arrived)}")
    print(f"  average days late: {arrived['Days_Late'].mean():.1f}")
    print(f"  average share delivered: {arrived['Share_Delivered'].mean():.0%}")
