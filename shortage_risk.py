

import pandas as pd

from data_preprocessing import load_clean_data
from demand_forecast import forecast_demand
from feature_engineering import FORECAST_DAYS
from supplier_analysis import add_risk_level, measure_suppliers

PAIR = ["Product_ID", "Warehouse_ID"]


def split_deliveries(deliveries, today):

    waiting = deliveries[deliveries["Actual_Delivery_Date"].isna()]

    is_uncertain = waiting["Is_Overdue"] | (waiting["Delivery_Status"] == "Unconfirmed")
    in_time = waiting["Promised_Date"] <= today + pd.Timedelta(days=FORECAST_DAYS)
    return waiting[~is_uncertain & in_time], waiting[is_uncertain]


def list_suppliers(incoming, suppliers):
    orders = incoming[PAIR + ["Supplier_ID"]].drop_duplicates().sort_values("Supplier_ID")
    orders["Label"] = orders["Supplier_ID"] + " (" + orders["Supplier_ID"].map(suppliers["Risk_Level"]) + ")"
    return orders.groupby(PAIR)["Label"].agg(", ".join)


def find_run_out_dates(daily, expected, risk, today):
    forecast = daily.pivot_table(index=PAIR, columns="Target_Date", values="Forecast")
    last_day = forecast.columns.max()
    forecast[last_day] += risk["Urgent_Order"] 
    tomorrow = today + pd.Timedelta(days=1)
    arrivals = expected.assign(Target_Date=expected["Promised_Date"].clip(lower=tomorrow))
    arriving = arrivals.pivot_table(
        index=PAIR, columns="Target_Date", values="Ordered_Units", aggfunc="sum"
    )
    arriving = arriving.reindex_like(forecast).fillna(0)
    stock_left = (arriving - forecast).cumsum(axis=1).add(risk["Current_Stock"], axis=0)
    is_short = stock_left < 0
    return is_short.idxmax(axis=1).where(is_short.any(axis=1))


def assess_shortage(demand, deliveries, urgent_orders=None):

    today = demand["Date"].max()
    daily, weekly = forecast_demand(demand)
    expected, uncertain = split_deliveries(deliveries, today)
    suppliers = add_risk_level(measure_suppliers(deliveries))

    risk = weekly.set_index(PAIR)
    risk["Current_Stock"] = demand[demand["Date"] == today].set_index(PAIR)["Closing_Stock"]
    risk["Expected_Deliveries"] = expected.groupby(PAIR)["Ordered_Units"].sum()
    risk["Uncertain_Deliveries"] = uncertain.groupby(PAIR)["Ordered_Units"].sum()
    risk["Urgent_Order"] = pd.Series(urgent_orders or {}, dtype=float)
    risk = risk.fillna(0)


    supply = risk["Current_Stock"] + risk["Expected_Deliveries"]
    best_supply = supply + risk["Uncertain_Deliveries"]
    risk["Shortage"] = (risk["Forecast"] + risk["Urgent_Order"] - supply).clip(lower=0)
    risk["Best_Case_Shortage"] = (risk["Low"] + risk["Urgent_Order"] - best_supply).clip(lower=0)
    risk["Worst_Case_Shortage"] = (risk["High"] + risk["Urgent_Order"] - supply).clip(lower=0)


    risk["Risk_Level"] = "Low"
    risk.loc[risk["Worst_Case_Shortage"] > 0, "Risk_Level"] = "Medium"
    risk.loc[risk["Best_Case_Shortage"] > 0, "Risk_Level"] = "High"

    risk["Runs_Out_On"] = find_run_out_dates(daily, expected, risk, today)
    risk["Waiting_For"] = list_suppliers(pd.concat([expected, uncertain]), suppliers)
    return risk.sort_values("Shortage", ascending=False).reset_index()


if __name__ == "__main__":
    demand, deliveries, documents = load_clean_data()
    risk = assess_shortage(demand, deliveries)

    print(risk["Risk_Level"].value_counts().to_string())
    columns = PAIR + ["Current_Stock", "Forecast", "Shortage", "Runs_Out_On", "Risk_Level", "Waiting_For"]
    at_risk = risk[risk["Risk_Level"] != "Low"]
    print(at_risk[columns].to_string(index=False, na_rep="-", float_format="{:.0f}".format))
