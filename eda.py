import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style="whitegrid")
def load_data() -> pd.DataFrame:
    """Load the Titanic dataset using Seaborn."""
    df = sns.load_dataset("titanic")
    return df
def inspect_data(df: pd.DataFrame) -> None:
    """Run standard EDA inspection methods."""
    print("=== DATASET SHAPE ===")
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}\n")
    print("=== DATAFRAME INFO ===")
    df.info()
    print("\n")
    print("=== SUMMARY STATISTICS ===")
    print(df.describe(include="all"))
    print("\n")
    print("=== MISSING VALUES ===")
    missing = df.isnull().sum()
    print(missing[missing > 0])
    print("\n")
def plot_distributions(df: pd.DataFrame) -> None:
    """Plot distributions for numeric columns, correlation heatmap, and top-10 categories."""
    # 1. Distribution of numeric columns (e.g., age and fare)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.histplot(df["age"].dropna(), bins=20, kde=True, ax=axes[0], color="skyblue")
    axes[0].set_title("Age Distribution")
    axes[0].set_xlabel("Age")
    sns.histplot(df["fare"], bins=30, kde=True, ax=axes[1], color="salmon")
    axes[1].set_title("Fare Distribution")
    axes[1].set_xlabel("Fare")
    plt.tight_layout()
    plt.savefig("numeric_distributions.png")
    plt.close()
    numeric_df = df.select_dtypes(include=[np.number])
    plt.figure(figsize=(8, 6))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("correlation_heatmap.png")
    plt.close()
    plt.figure(figsize=(8, 5))
    top_categories = df["embark_town"].value_counts().head(10)
    sns.barplot(
     x=top_categories.values,
        y=top_categories.index,
        hue=top_categories.index,
        palette="viridis",
        legend=False
    )
    plt.title("Top Embarkation Towns")
    plt.xlabel("Passenger Count")
    plt.ylabel("Town")
    plt.tight_layout()
    plt.savefig("top_categories.png")
    plt.close()
    print("Plots saved successfully as PNG files.")
if __name__ == "__main__":
    titanic_df = load_data()
    inspect_data(titanic_df)
    plot_distributions(titanic_df)
