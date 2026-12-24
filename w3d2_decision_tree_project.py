import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

# 1. Load built-in dataset locally (no internet required)
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target  # 0 = Malignant, 1 = Benign

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Compare max_depth = 2, 4, 8
depths = [2, 4, 8]
results = []
models = {}

for d in depths:
    clf = DecisionTreeClassifier(max_depth=d, random_state=42)
    clf.fit(X_train, y_train)
    train_acc = clf.score(X_train, y_train)
    test_acc = clf.score(X_test, y_test)
    results.append({
        'max_depth': d,
        'Train Accuracy': round(train_acc, 4),
        'Test Accuracy': round(test_acc, 4)
    })
    models[d] = clf

results_df = pd.DataFrame(results)
print("=== Decision Tree Depth Comparison ===")
print(results_df.to_string(index=False))

# 3. Visualize the best balanced tree (max_depth=4)
best_model = models[4]
plt.figure(figsize=(20, 8))
plot_tree(
    best_model,
    feature_names=X_train.columns,
    class_names=['Malignant', 'Benign'],
    filled=True,
    max_depth=3,
    fontsize=9
)
plt.title("Decision Tree Visualization (max_depth=4)")
plt.tight_layout()
plt.savefig("w3d2_decision_tree.png", dpi=150)
plt.show()
