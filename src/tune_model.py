"""
tune_model.py

Hyperparameter tuning logic for Random Forest.
"""
from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier

def tune_random_forest(X_train, y_train):
    """
    Performs hyperparameter tuning for Random Forest using RandomizedSearchCV.
    """
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'bootstrap': [True, False],
        'class_weight': ['balanced', None],
        'criterion': ['gini', 'entropy']
    }
    
    rf = RandomForestClassifier(random_state=42)
    search = RandomizedSearchCV(rf, param_distributions=param_grid, n_iter=10, cv=5, scoring='roc_auc', random_state=42, n_jobs=-1)
    search.fit(X_train, y_train)
    
    return search.best_estimator_, search.best_params_
