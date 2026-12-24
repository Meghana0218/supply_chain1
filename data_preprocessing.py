

import pandas as pd

from data_ingestion import load_data


def clean_demand(demand):

    demand = demand.copy()
    demand["Date"] = pd.to_datetime(demand["Date"])


    demand["Orders_Was_Missing"] = demand["Customer_Orders"].isna()
    demand["Receipt_Was_Missing"] = demand["Units_Received"].isna()

    is_stockout = demand["Notes"].str.contains("Stockout", na=False)
    can_fill = demand["Orders_Was_Missing"] & ~is_stockout
    demand.loc[can_fill, "Customer_Orders"] = demand["Units_Sold"]


    received = demand["Closing_Stock"] - demand["Opening_Stock"] + demand["Units_Sold"]
    demand["Units_Received"] = demand["Units_Received"].fillna(received)

    return demand


def clean_deliveries(deliveries, last_date):

    deliveries = deliveries.copy()
    for column in ["Order_Date", "Promised_Date", "Actual_Delivery_Date"]:
        deliveries[column] = pd.to_datetime(deliveries[column])


    not_arrived = deliveries["Actual_Delivery_Date"].isna()
    deliveries["Is_Overdue"] = not_arrived & (deliveries["Promised_Date"] < last_date)

    return deliveries


def clean_documents(documents):

    documents = documents.copy()
    documents["Effective_Date"] = pd.to_datetime(documents["Effective_Date"])
    return documents


def check_data(demand, deliveries, documents):

    if demand.duplicated(["Date", "Product_ID", "Warehouse_ID"]).any():
        raise ValueError("Demand table has duplicate rows for the same day")
    if deliveries["PO_ID"].duplicated().any():
        raise ValueError("Deliveries table has duplicate purchase orders")
    if documents["Document_ID"].duplicated().any():
        raise ValueError("Documents table has duplicate document IDs")

    expected_closing = demand["Opening_Stock"] + demand["Units_Received"] - demand["Units_Sold"]
    if (expected_closing != demand["Closing_Stock"]).any():
        raise ValueError("Stock figures do not add up")


def load_clean_data():

    demand, deliveries, documents = load_data()

    demand = clean_demand(demand)
    last_date = demand["Date"].max()  # the latest day in the data is treated as "today"
    deliveries = clean_deliveries(deliveries, last_date)
    documents = clean_documents(documents)

    check_data(demand, deliveries, documents)
    return demand, deliveries, documents


if __name__ == "__main__":
    demand, deliveries, documents = load_clean_data()

    orders_missing = demand["Orders_Was_Missing"].sum()
    orders_still_blank = demand["Customer_Orders"].isna().sum()
    print(f"Blank customer orders: {orders_missing}")
    print(f"  filled from units sold: {orders_missing - orders_still_blank}")
    print(f"  left blank (stockout days): {orders_still_blank}")
    print(f"Blank receipts worked out from stock: {demand['Receipt_Was_Missing'].sum()}")
    print(f"Deliveries not arrived: {deliveries['Actual_Delivery_Date'].isna().sum()}")
    print(f"  past their promised date: {deliveries['Is_Overdue'].sum()}")
