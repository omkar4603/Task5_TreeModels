# Task 5 – Decision Trees and Random Forests
# Author: Omkar
# Objective: Train Decision Tree & Random Forest models, visualize, and evaluate

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import numpy as np
import os

print("=== Task 5: Decision Trees and Random Forests ===")

# --- Create results directory ---
os.makedirs("results", exist_ok=True)

# --- Load dataset ---
data = load_breast_cancer()
X, y = data.data, data.target
print(f"Loaded dataset with {X.shape[0]} samples and {X.shape[1]} features.")

# --- Split dataset ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Decision Tree Classifier ---
dt = DecisionTreeClassifier(random_state=42, max_depth=4)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)
dt_acc = accuracy_score(y_test, y_pred_dt)

# --- Random Forest Classifier ---
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
rf_acc = accuracy_score(y_test, y_pred_rf)

# --- Cross-validation ---
rf_cv = cross_val_score(rf, X, y, cv=5).mean()

# --- Save Metrics ---
with open("results/metrics.txt", "w") as f:
    f.write(f"Decision Tree Accuracy: {dt_acc:.4f}\n")
    f.write(f"Random Forest Accuracy: {rf_acc:.4f}\n")
    f.write(f"Random Forest CV Accuracy: {rf_cv:.4f}\n")
    f.write("\nClassification Report (Random Forest):\n")
    f.write(classification_report(y_test, y_pred_rf))

# --- Plot 1: Decision Tree ---
plt.figure(figsize=(20, 10))
plot_tree(
    dt,
    filled=True,
    feature_names=data.feature_names,
    class_names=data.target_names,
    rounded=True,
    fontsize=8
)
plt.title("Decision Tree Visualization")
plt.savefig("results/tree.png", bbox_inches="tight")
plt.close()

# --- Plot 2: Random Forest Feature Importances ---
importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(10, 8))
sns.barplot(x=importances[indices], y=np.array(data.feature_names)[indices])
plt.title("Random Forest Feature Importances")
plt.xlabel("Importance Score")
plt.ylabel("Feature Name")
plt.tight_layout()
plt.savefig("results/feature_imp.png", bbox_inches="tight")
plt.close()

# --- Plot 3: Accuracy Comparison ---
models = ["Decision Tree", "Random Forest"]
accuracies = [dt_acc, rf_acc]

plt.figure(figsize=(6, 4))
sns.barplot(x=models, y=accuracies)
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.ylim(0.8, 1.0)
for i, acc in enumerate(accuracies):
    plt.text(i, acc + 0.005, f"{acc:.3f}", ha="center", fontsize=10)
plt.savefig("results/rf.png", bbox_inches="tight")
plt.close()

# --- Final Output ---
print(f"Decision Tree Accuracy: {dt_acc:.4f}")
print(f"Random Forest Accuracy: {rf_acc:.4f}")
print(f"Random Forest CV Accuracy: {rf_cv:.4f}")
print("\n Done! Check the 'results/' folder for generated plots and metrics.")
