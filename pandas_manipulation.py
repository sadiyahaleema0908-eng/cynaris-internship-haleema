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

   
    df_sales["net_sales"] = df_sales.apply(
        lambda row: round(row["sales"] * (1 - row["discount"]), 2), axis=1
    )
    sales_cols = [col for col in df_sales.columns if "sales" in col]
    print(f"\nSales columns tracked: {sales_cols}")

   
    filtered_df = df_sales[
        (df_sales["category"] == "Electronics") & (df_sales["net_sales"] > 30000)
    ]
    print("\n--- Filtered High-Value Electronics Orders ---")
    print(filtered_df)

  
    city_summary = (
        df_sales.groupby("city", as_index=False)
        .agg(total_net_sales=("net_sales", "sum"), total_items=("quantity", "sum"))
        .sort_values(by="total_net_sales", ascending=False)
    )
    print("\n--- GroupBy Summary by City ---")
    print(city_summary)

  
    merged_df = pd.merge(df_sales, df_regions, on="city", how="left")
    print("\n--- Merged DataFrame (Sales + Zone) ---")
    print(merged_df.head())

   
    pivot_df = pd.pivot_table(
        merged_df,
        values="net_sales",
        index="zone",
        columns="category",
        aggfunc="sum",
        fill_value=0.0,
    )
    print("\n--- Pivot Table: Net Sales by Zone & Category ---")
    print(pivot_df)

if __name__ == "__main__":
    main()
