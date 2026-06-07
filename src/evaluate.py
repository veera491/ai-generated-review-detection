"""
evaluate.py

Evaluation metrics for the classification models.
"""
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report

def evaluate_model(y_true, y_pred, y_prob):
    """
    Calculates and returns various classification metrics.
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1_score': f1_score(y_true, y_pred),
        'roc_auc': roc_auc_score(y_true, y_prob)
    }
    return metrics

def print_evaluation(y_true, y_pred):
    """
    Prints a detailed classification report.
    """
    print(classification_report(y_true, y_pred))
