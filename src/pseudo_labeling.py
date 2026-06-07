"""
pseudo_labeling.py

Helper functions for pseudo-labeling unlabeled data.
"""
import numpy as np

def generate_pseudo_labels(model, X_unlabeled, threshold=0.8):
    """
    Predicts probabilities and selects instances with high confidence for pseudo-labeling.
    """
    probs = model.predict_proba(X_unlabeled)
    max_probs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    
    high_conf_indices = np.where(max_probs >= threshold)[0]
    
    return X_unlabeled[high_conf_indices], preds[high_conf_indices]
