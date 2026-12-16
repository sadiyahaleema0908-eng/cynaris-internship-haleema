import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import RFE, SelectKBest, chi2, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    MinMaxScaler,
    Normalizer,
    RobustScaler,
    StandardScaler,
)

# 1. Load the encoded dataset created in Step 2
df = pd.read_csv("encoded_df.csv")
target_col = "survived"  # Change to "Survived" if capitalized in your CSV

X = df.drop(columns=[target_col]).select_dtypes(include=[np.number]).fillna(0)
y = df[target_col]

# Pick continuous numerical columns for distribution plots
num_cols = [c for c in ["age", "fare", "family_size", "fare_per_person"] if c in X.columns]
if not num_cols:
    num_cols = list(X.columns[:3])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Apply StandardScaler, MinMaxScaler, RobustScaler, and Normalizer
scalers = {
    "StandardScaler": StandardScaler(),
    "MinMaxScaler": MinMaxScaler(),
    "RobustScaler": RobustScaler(),
}

scaled_data = {}
for name, scaler in scalers.items():
    temp = X_train.copy()
    temp[num_cols] = scaler.fit_transform(X_train[num_cols])
    scaled_data[name] = temp

normalizer = Normalizer()
X_normalized = pd.DataFrame(
    normalizer.fit_transform(X_train),
    columns=X_train.columns,
    index=X_train.index,
)
print("Normalizer sample (row L2 norm = 1):\n", X_normalized.head(2), "\n")

# 3. Plot before/after distributions and save as PNG
fig, axes = plt.subplots(len(num_cols), 4, figsize=(16, 4 * len(num_cols)))
if len(num_cols) == 1:
    axes = np.expand_dims(axes, axis=0)

for i, col in enumerate(num_cols):
    axes[i, 0].hist(X_train[col], bins=25, color="steelblue", edgecolor="black")
    axes[i, 0].set_title(f"Raw: {col}")

    for j, name in enumerate(["StandardScaler", "MinMaxScaler", "RobustScaler"], start=1):
        axes[i, j].hist(scaled_data[name][col], bins=25, color="teal", edgecolor="black")
        axes[i, j].set_title(f"{name}: {col}")

plt.tight_layout()
plt.savefig("scaling_before_after.png", dpi=150)
plt.close()
print("Saved scaling_before_after.png\n")

# 4. SelectKBest with f_classif and chi2
k = min(5, X_train.shape[1])
X_nonneg = MinMaxScaler().fit_transform(X_train)  # chi2 requires non-negative values

f_sel = SelectKBest(score_func=f_classif, k=k).fit(X_train, y_train)
chi_sel = SelectKBest(score_func=chi2, k=k).fit(X_nonneg, y_train)

comparison_df = pd.DataFrame({
    "Feature": X_train.columns,
    "f_classif_score": np.round(f_sel.scores_, 3),
    "f_rank": pd.Series(f_sel.scores_).rank(ascending=False).astype(int),
    "chi2_score": np.round(chi_sel.scores_, 3),
    "chi2_rank": pd.Series(chi_sel.scores_).rank(ascending=False).astype(int),
}).sort_values("f_rank")

print("=== SelectKBest Comparison (f_classif vs chi2) ===")
print(comparison_df.to_string(index=False), "\n")

# 5. RFE with LogisticRegression (top 5 features)
X_train_scaled = StandardScaler().fit_transform(X_train)
model = LogisticRegression(max_iter=1000, random_state=42)
rfe = RFE(estimator=model, n_features_to_select=k)
rfe.fit(X_train_scaled, y_train)

rfe_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Selected": rfe.support_,
    "RFE_Rank": rfe.ranking_,
}).sort_values(["RFE_Rank", "Feature"])

print("=== RFE Top 5 Features & Elimination Order ===")
print(rfe_df.to_string(index=False))
