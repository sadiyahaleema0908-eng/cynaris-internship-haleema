import numpy as np
import pandas as pd

def create_messy_dataset() -> str:
    """Create a messy Indian customer orders CSV with nulls, duplicates, and noise."""
    raw_csv = """order_id,customer_city,product,price,quantity,rating
201, bengaluru ,Laptop,55000,1,4.5
202,Mumbai,Headphones,2500,2,4.0
202,Mumbai,Headphones,2500,2,4.0
203,DELHI,Smartphone,,1,4.8
204,Chennai,Keyboard,1200,-3,3.9
205,hyderabad,Monitor,18000,1,
206,,Mouse,600,4,4.2
207,Kolkata,Tablet,22000,2,9.5
208,Bengaluru,Smartwatch,8500,1,4.1
209,Mumbai,Charger,invalid_price,3,3.8
"""
    file_path = "raw_indian_orders.csv"
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(raw_csv.strip())
    return file_path

def inspect_data(df: pd.DataFrame) -> None:
    """Print shape, data types, missing values, and duplicate counts."""
    print("=== 1. RAW DATA INSPECTION ===")
    print(f"Shape: {df.shape}")
    print("\nData Types:\n", df.dtypes)
    print("\nMissing Values per Column:\n", df.isnull().sum())
    print(f"\nExact Duplicate Rows: {df.duplicated().sum()}")
    print("\nRaw Preview:\n", df)

def main() -> None:
    file_path = create_messy_dataset()
    df_raw = pd.read_csv(file_path)
    inspect_data(df_raw)

if __name__ == "__main__":
    main()
