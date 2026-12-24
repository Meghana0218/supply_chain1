

from pathlib import Path

import pandas as pd

DATA_FILE = Path(__file__).parent.parent / "data" / "supply_chain_data.xlsx"
SHEET_NAMES = ["Demand_Inventory", "Supplier_Deliveries", "Operational_Documents"]


def load_data(file_path=DATA_FILE):

    if not Path(file_path).exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    sheets = pd.read_excel(file_path, sheet_name=None)

    for name in SHEET_NAMES:
        if name not in sheets:
            raise ValueError(f"Sheet '{name}' is missing from {file_path}")

    demand = sheets["Demand_Inventory"]
    deliveries = sheets["Supplier_Deliveries"]
    documents = sheets["Operational_Documents"]
    return demand, deliveries, documents


if __name__ == "__main__":
    demand, deliveries, documents = load_data()
    print(f"Demand and inventory: {len(demand)} rows")
    print(f"Supplier deliveries:  {len(deliveries)} rows")
    print(f"Documents:            {len(documents)} rows")
