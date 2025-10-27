# plots.py
import matplotlib.pyplot as plt
from sklearn import tree

def plot_tree_graph(model, feature_names, save_path):
    """Visualize a decision tree."""
    plt.figure(figsize=(16, 10))
    tree.plot_tree(
        model,
        feature_names=feature_names,
        filled=True,
        rounded=True,
        class_names=["malignant", "benign"],
        fontsize=8
    )
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_feature_importances(model, feature_names, save_path):
    """Plot feature importances for tree-based models."""
    importances = model.feature_importances_
    indices = importances.argsort()[::-1]

    plt.figure(figsize=(10, 6))
    plt.barh(range(len(importances)), importances[indices][::-1], align="center")
    plt.yticks(range(len(importances)), feature_names[indices][::-1])
    plt.xlabel("Importance")
    plt.title("Feature Importances (Random Forest)")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
