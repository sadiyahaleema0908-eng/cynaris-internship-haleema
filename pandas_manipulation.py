import os
import pandas as pd


def create_sample_datasets() -> None:
             """Create sample Indian CSV datasets for manipulation."""
sales_data = """order_id,city,category,sales,quantity,discount
101,Bengaluru,Electronics,45000,2,0.10
102,Mumbai,Clothing,3200,4,0.05
103,Delhi,Electronics,28000,1,0.15
104,Chennai,Groceries,1500,10,0.00
105,Bengaluru,Clothing,5400,3,0.10
106,Hyderabad,Electronics,62000,2,0.12
107,Mumbai,Groceries,2100,8,0.05
108,Delhi,Clothing,4100,2,0.00
109,Kolkata,Electronics,31000,1,0.08
110,Chennai,Electronics,52000,3,0.10
111,Hyderabad,Groceries,1800,6,0.00
112,Bengaluru,Groceries,2900,9,0.05
"""
region_data = """city,zone,tier
Bengaluru,South,Tier-1
Mumbai,West,Tier-1
Delhi,North,Tier-1
Chennai,South,Tier-1
Hyderabad,South,Tier-1
Kolkata,East,Tier-1
"""
with open("indian_sales.csv", "w", encoding="utf-8") as f:
        f.write(sales_data.strip())

with open("city_regions.csv", "w", encoding="utf-8") as f:
        f.write(region_data.strip())


def main() -> None:
    # 1. Load Indian dataset (CSV) into Pandas DataFrame
    create_sample_datasets()
    df_sales = pd.read_csv("indian_sales.csv")
    df_regions = pd.read_csv("city_regions.csv")

    print("--- Dataset Shape ---")
    print(df_sales.shape)

    print("\n--- Data Types ---")
    print(df_sales.dtypes)

    print("\n--- First 10 Rows ---")
    print(df_sales.head(10))


if __name__ == "__main__":
    main()
 