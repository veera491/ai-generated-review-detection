"""
train_baseline.py

Helper script for training the baseline Random Forest classifier.
"""
from sklearn.ensemble import RandomForestClassifier

def train_rf_baseline(X_train, y_train):
    """
    Trains a baseline Random Forest model.
    """
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    return rf_model
