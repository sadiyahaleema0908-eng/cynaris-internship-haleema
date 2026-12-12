
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style="whitegrid")
np.random.seed(42)
def generate_sample_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate simulated ML training metrics and feature dataset."""
    epochs = np.arange(1, 21)
    training_df = pd.DataFrame({
        "epoch": epochs,
        "train_loss": 2.5 * np.exp(-0.15 * epochs) + 0.05 * np.random.randn(20),
        "val_loss": 2.6 * np.exp(-0.12 * epochs) + 0.08 * np.random.randn(20),
    })
    features_df = pd.DataFrame({
        "experience_years": np.random.uniform(1, 15, 100),
        "projects_completed": np.random.randint(2, 30, 100),
        "department": np.random.choice(["AI/ML", "Data Eng", "Backend", "Cloud"], 100),
    })
    features_df["salary_lpa"] = (
        4.5
        + 1.4 * features_df["experience_years"]
        + 0.25 * features_df["projects_completed"]
        + np.random.normal(0, 2.0, 100)
    )
    return training_df, features_df
def create_visualizations(training_df: pd.DataFrame, features_df: pd.DataFrame) -> None:
    """Create and save a 2x2 dashboard covering trends, distributions, and correlations."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("W1D5: Data Visualisation Dashboard (Matplotlib & Seaborn)", fontsize=14, fontweight="bold")
    sns.lineplot(data=training_df, x="epoch", y="train_loss", marker="o", label="Train Loss", ax=axes[0, 0])
    sns.lineplot(data=training_df, x="epoch", y="val_loss", marker="s", label="Val Loss", ax=axes[0, 0])
    axes[0, 0].set_title("Model Training & Validation Loss Trend")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    sns.histplot(data=features_df, x="salary_lpa", kde=True, bins=15, color="teal", ax=axes[0, 1])
    axes[0, 1].set_title("Salary Distribution (LPA)")
    axes[0, 1].set_xlabel("Salary (INR Lakhs)")
    axes[0, 1].set_ylabel("Frequency")
    sns.scatterplot(
        data=features_df,
        x="experience_years",
        y="salary_lpa",
        hue="department",
        palette="viridis",
        ax=axes[1, 0],
    )
    axes[1, 0].set_title("Experience vs. Salary by Department")
    axes[1, 0].set_xlabel("Experience (Years)")
    axes[1, 0].set_ylabel("Salary (INR Lakhs)")
    numeric_cols = features_df[["experience_years", "projects_completed", "salary_lpa"]]
    corr_matrix = numeric_cols.corr()
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5, ax=axes[1, 1])
    axes[1, 1].set_title("Feature Correlation Heatmap")
    plt.subplots_adjust(top=0.90, bottom=0.08, hspace=0.35, wspace=0.25)
    plt.savefig("w1d5_visualizations.png", dpi=150)
    plt.savefig("w1d5_visualizations.png", dpi=150)
    print("Saved dashboard plot to 'w1d5_visualizations.png'")
    plt.show()
if __name__ == "__main__":
    train_data, feature_data = generate_sample_data()
    create_visualizations(train_data, feature_data)
