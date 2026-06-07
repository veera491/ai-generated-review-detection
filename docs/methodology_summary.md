# Methodology Summary

This project implements an Advanced Machine Learning workflow for detecting AI-generated vs human-written reviews and comments. The workflow strictly follows the **CRISP-DM** (Cross-Industry Standard Process for Data Mining) model.

## CRISP-DM Phases

### 1. Business Understanding
The rapid advancement of LLMs has led to a proliferation of AI-generated content. The objective of this project is to distinguish AI-generated reviews and comments from human-written ones to combat deceptive content, misinformation, and preserve trust in online platforms.

### 2. Data Understanding
The project utilized four main datasets:
1. Detect AI Generated vs Student Generated Text
2. AI vs Human Text
3. Amazon Product Reviews
4. IMDB Dataset of 50K Movie Reviews

Exploratory Data Analysis (EDA) was conducted to understand the data distribution:
- Text length and average word length analysis.
- Word frequency analysis to find common terms.
- Word clouds to visualize the most prominent words in labeled and unlabeled data.
- The total data scope included 487,898 labeled entries and 443,079 unlabeled entries.

### 3. Data Preparation
Comprehensive data preparation was performed to clean and structure the data for modeling:
- HTML and special-character cleaning.
- Missing-value and duplicate handling.
- Text normalization (lowercasing).
- Stopword removal and lemmatization.
- Emoji/emoticon handling.
- Label encoding.
- Tokenization and padding of text sequences.
- Imbalance checking across datasets.
- The data was split into 60% training, 20% validation, and 20% testing sets.

### 4. Modeling
The modeling phase focused on Random Forest classifiers:
- **Baseline Model:** A baseline Random Forest model was trained on the labeled dataset.
- **Pseudo-Labeling:** The baseline model was used to predict labels for the 443,079 unlabeled entries. High-confidence predictions were used as pseudo-labels.
- **Tuned Model:** Hyperparameter tuning was performed on the Random Forest model using seven parameters: `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `bootstrap`, `class_weight`, and `criterion`.

### 5. Evaluation
Models were evaluated using Accuracy, Precision, Recall, F1-score, and AUC-ROC.
- The baseline model achieved 0.87 Accuracy and 0.95 AUC-ROC.
- The pseudo-labeled model achieved 0.87 Accuracy and 0.94 AUC-ROC.
- The final tuned model achieved a validation accuracy of 0.84 after 5-fold cross-validation, and test evaluation metrics of 0.85 Accuracy, 0.89 Precision, 0.68 Recall, 0.77 F1-score, and 0.94 AUC-ROC.
- **Explainable AI (XAI)** techniques including LIME, Feature Importance analysis, and Partial Dependence Plots (PDPs) were used to explain the tuned model's decision-making process.

### 6. Deployment Discussion
This project serves as an academic prototype and research study. It has not been deployed to production or integrated into live platforms. The deployment phase in this CRISP-DM lifecycle is limited to documentation, methodology summarization, and local reproducibility.

## Limitations
- Only four datasets were used for training and testing.
- Random Forest was the primary algorithm utilized.
- No deep learning models (e.g., Transformers, LSTMs) were implemented.
- The project is an academic prototype with no production integration.
- The full datasets are not included in the repository due to size constraints.
