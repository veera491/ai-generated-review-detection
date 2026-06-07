# AI-Generated Review & Comment Detection

## Overview
This project detects AI-generated vs human-written reviews and comments using NLP preprocessing, Random Forest classification, pseudo-labeling, hyperparameter tuning, and explainable AI. The goal is to provide a robust machine learning pipeline for text classification.

## Problem Statement
The proliferation of LLMs has led to a surge in AI-generated reviews and comments. This influx of potentially fake or deceptive content contributes to misinformation and a significant loss of trust in online platforms. Distinguishing between human-written and AI-generated text is a critical step in preserving content integrity.

## Project Objectives
- Analyze AI-generated and human-written text data.
- Build a machine learning classifier to detect AI-generated text.
- Compare baseline and pseudo-labeled Random Forest models.
- Tune the model using hyperparameter search for optimal performance.
- Evaluate performance using comprehensive classification metrics.
- Explain model behavior using Explainable AI (XAI) techniques.

## Dataset
- Four distinct datasets were used for training and evaluation.
- The project utilized 487,898 labeled entries and 443,079 unlabeled entries.
- Dataset files are not included in this repository due to size constraints and licensing.
- See `data/README.md` for setup instructions.

## Methodology
The project strictly adhered to the CRISP-DM methodology:
1. Business Understanding
2. Data Understanding
3. Data Preparation
4. Modeling
5. Evaluation
6. Deployment discussion (academic prototype only)

## Data Preprocessing
Extensive data preparation was performed, including:
- HTML and special-character cleaning
- Missing-value handling
- Duplicate removal
- Text normalization (lowercasing)
- Stopword removal
- Lemmatization
- Emoji/emoticon handling
- Label encoding
- Tokenization and sequence padding
- Imbalance checking

## Exploratory Data Analysis
EDA highlighted key characteristics of the text:
- Text length analysis
- Average word length
- Word frequency analysis
- Word clouds
- Labeled vs unlabeled data comparison

## Modeling
Several models and techniques were applied:
- Random Forest baseline model
- Pseudo-labeling on unlabeled data
- Combined-data model training
- Hyperparameter-tuned Random Forest

## Results
The performance of the models is summarized below:

| Model | Accuracy | Precision | Recall | F1-score | AUC-ROC |
|---|---:|---:|---:|---:|---:|
| Baseline Random Forest | 0.87 | 0.89 | 0.75 | 0.81 | 0.95 |
| Pseudo-Labeled Random Forest | 0.87 | 0.86 | 0.77 | 0.81 | 0.94 |
| Tuned Random Forest | 0.85 | 0.89 | 0.68 | 0.77 | 0.94 |

*Note: The baseline model performed better than the pseudo-labeled model on precision and AUC-ROC, while the tuned model is reported as the final model with 0.94 AUC-ROC and explainability analysis.*

## Explainable AI
To interpret model predictions, the following XAI techniques were employed:
- LIME (Local Interpretable Model-agnostic Explanations)
- Feature importance analysis
- Partial Dependence Plots (PDPs)

## How to Run
Ensure you have Python installed, then set up the environment:

```bash
python -m venv .venv
```

For macOS/Linux:
```bash
source .venv/bin/activate
```

For Windows:
```bash
.venv\Scripts\activate
```

Install the required packages:
```bash
pip install -r requirements.txt
```

Launch the Jupyter Notebook:
```bash
jupyter notebook notebooks/ai_generated_review_detection.ipynb
```

*Note: The full datasets are not included, so the notebook requires compatible dataset files placed under `data/raw/` or path updates.*

## Project Structure
```text
ai-generated-review-detection-clean/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── notebooks/
│   └── ai_generated_review_detection.ipynb
├── src/
│   ├── preprocessing.py
│   ├── train_baseline.py
│   ├── pseudo_labeling.py
│   ├── tune_model.py
│   ├── evaluate.py
│   └── explainability.py
├── reports/
│   └── AML_Report.pdf
├── results/
│   ├── README.md
│   └── figures/
├── data/
│   └── README.md
└── docs/
    └── methodology_summary.md
```

## My Contribution
- Developed the notebook-based ML workflow.
- Performed data preprocessing and EDA.
- Built Random Forest baseline, pseudo-labeled, and tuned model workflows.
- Evaluated models using accuracy, precision, recall, F1-score, AUC-ROC, ROC curve, and confusion matrix.
- Applied explainable AI using LIME, feature importance, and PDPs.

## Resume Bullet
- Built an AI-generated text detection pipeline using CRISP-DM by preprocessing 487K+ labeled and 443K+ unlabeled review/comment records, training Random Forest baseline and pseudo-labeled models, tuning seven hyperparameters, and evaluating explainability with LIME, feature importance, and PDPs.
- Selected the tuned Random Forest for AI-generated review/comment classification with 0.85 accuracy, 0.89 precision, 0.77 F1-score, and 0.94 AUC-ROC, supported by ROC, confusion matrix, and explainable-AI analysis.

## Limitations
- Only four datasets.
- Random Forest was the main algorithm.
- No deep learning models were implemented.
- Full datasets are not included.
- No production deployment.
- Model may need retraining for new domains or newer LLM-generated text.

## Future Work
- Add transformer-based models.
- Add BERT/RoBERTa comparison.
- Add deep learning baselines.
- Improve pseudo-labeling quality.
- Build a Streamlit/FastAPI demo.
- Add model monitoring and drift detection.
- Expand to multilingual datasets.
