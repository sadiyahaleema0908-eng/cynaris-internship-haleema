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

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean duplicates, text formatting, invalid numbers, missing values, and outliers."""
    cleaned = df.copy()

    # 1. Remove exact duplicate rows
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    # 2. Standardize city names (strip whitespace, title case, fill missing with 'Unknown')
    cleaned["customer_city"] = (
        cleaned["customer_city"].fillna("Unknown").str.strip().str.title()
    )

    # 3. Convert price to numeric (coerce bad strings to NaN) and fill with median
    cleaned["price"] = pd.to_numeric(cleaned["price"], errors="coerce")
    median_price = float(np.nanmedian(cleaned["price"].to_numpy()))
    cleaned["price"] = cleaned["price"].fillna(median_price)

    # 4. Fix negative quantities using NumPy abs()
    cleaned["quantity"] = np.abs(cleaned["quantity"].to_numpy())

    # 5. Clip out-of-range ratings to [1.0, 5.0] and fill missing ratings with mean
    cleaned["rating"] = np.clip(cleaned["rating"].to_numpy(), 1.0, 5.0)
    mean_rating = round(float(np.nanmean(cleaned["rating"].to_numpy())), 2)
    cleaned["rating"] = cleaned["rating"].fillna(mean_rating)

    # 6. Compute total_amount using vectorized NumPy multiplication
    cleaned["total_amount"] = np.multiply(
        cleaned["price"].to_numpy(), cleaned["quantity"].to_numpy()
    )

    return cleaned

def run_tests(df: pd.DataFrame) -> None:
    """Verify data quality constraints after cleaning."""
    assert df.isnull().sum().sum() == 0, "Test failed: Null values still exist!"
    assert df.duplicated().sum() == 0, "Test failed: Duplicate rows still exist!"
    assert (df["quantity"] > 0).all(), "Test failed: Non-positive quantity found!"
    assert df["rating"].between(1.0, 5.0).all(), "Test failed: Rating out of bounds!"
    print("\nAll data quality tests passed successfully!")

def main() -> None:
    file_path = create_messy_dataset()
    df_raw = pd.read_csv(file_path)
    inspect_data(df_raw)

    df_clean = clean_data(df_raw)
    print("\n=== 2. CLEANED DATA OUTPUT ===")
    print(df_clean)
    print("\n=== 3. SUMMARY STATISTICS ===")
    print(df_clean.describe())

    run_tests(df_clean)
    df_clean.to_csv("cleaned_indian_orders.csv", index=False)

if __name__ == "__main__":
    main()
