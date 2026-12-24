

from data_preprocessing import load_clean_data
from feature_engineering import build_delivery_features


LATE_SHARE_LIMIT = 0.5 
OVERDUE_LIMIT = 3 


def measure_suppliers(deliveries):
    arrived = build_delivery_features(deliveries)
    arrived["Was_Late"] = arrived["Days_Late"] > 0
    by_supplier = arrived.groupby("Supplier_ID")
    
    suppliers = by_supplier[["Was_Late", "Days_Late"]].mean()
    suppliers.columns = ["Share_Late", "Average_Days_Late"]

    units = by_supplier[["Delivered_Units", "Ordered_Units"]].sum()
    suppliers["Share_Of_Units_Delivered"] = units["Delivered_Units"] / units["Ordered_Units"]


    suppliers["Overdue_Orders"] = deliveries.groupby("Supplier_ID")["Is_Overdue"].sum()
    return suppliers


def add_risk_level(suppliers):
    suppliers = suppliers.copy()
    often_late = suppliers["Share_Late"] > LATE_SHARE_LIMIT
    many_overdue = suppliers["Overdue_Orders"] >= OVERDUE_LIMIT

    warning_signs = often_late.astype(int) + many_overdue.astype(int)
    suppliers["Risk_Level"] = warning_signs.map({0: "Low", 1: "Medium", 2: "High"})
    return suppliers


if __name__ == "__main__":
    demand, deliveries, documents = load_clean_data()
    suppliers = add_risk_level(measure_suppliers(deliveries))
    print(suppliers.round(2).to_string())
