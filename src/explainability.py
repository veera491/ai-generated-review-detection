"""
explainability.py

Explainable AI utilities including LIME and Feature Importance visualization.
"""
import matplotlib.pyplot as plt
import numpy as np

def plot_feature_importance(model, feature_names, top_n=20):
    """
    Plots the top N important features for a trained Random Forest model.
    """
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    
    plt.figure(figsize=(10, 6))
    plt.title("Feature Importances")
    plt.bar(range(top_n), importances[indices], align="center")
    plt.xticks(range(top_n), [feature_names[i] for i in indices], rotation=90)
    plt.tight_layout()
    plt.show()
