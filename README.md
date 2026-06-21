# Phishing Email Detection Model

A machine learning model built with **Scikit-learn** that classifies emails as
**Phishing** or **Safe** based on textual content and URL/keyword-based features.

## Key Features

- Trains on a labeled dataset of phishing and legitimate emails
- Extracts and analyzes email features:
  - Number of URLs and suspicious/spoofed domains
  - Urgency keywords ("urgent", "suspended", "verify now", etc.)
  - Money/reward keywords ("prize", "refund", "claim now", etc.)
  - Requests for sensitive info (passwords, bank details, etc.)
  - TF-IDF text features (word/phrase patterns)
- Classifies emails as **"Phishing"** or **"Safe"**
- Displays accuracy, classification report, and a confusion matrix

## Project Structure

```
phishing-detector/
├── data/
│   └── emails.csv              # Generated dataset (phishing + legit emails)
├── src/
│   ├── generate_dataset.py     # Builds the dataset
│   ├── features.py             # Feature extraction (URLs, keywords, TF-IDF helpers)
│   ├── train_model.py          # Main training + evaluation pipeline
│   └── predict_email.py        # Demo script to classify a custom email
├── outputs/
│   ├── confusion_matrix.png    # Generated after training
│   ├── metrics_report.txt      # Accuracy + classification report
│   ├── phishing_model.joblib   # Saved trained model
│   └── tfidf_vectorizer.joblib # Saved TF-IDF vectorizer
├── requirements.txt
└── README.md
```

## How It Works

1. **Dataset**: `generate_dataset.py` creates a labeled dataset of 1,000 emails
   (500 phishing, 500 legitimate), with realistic phishing patterns: urgency
   language, fake reward offers, spoofed domains, suspicious URLs.
2. **Feature extraction** (`features.py`):
   - TF-IDF vectorization on email subject + body
   - Hand-crafted signals: URL count, suspicious domains, urgency/money/
     sensitive-info keyword counts, exclamation marks, email length
3. **Model**: `train_model.py` trains a `LogisticRegression` classifier on the
   combined feature set, evaluates on a held-out test set, and prints/saves
   accuracy, a classification report, and a confusion matrix.
4. **Inference demo**: `predict_email.py` loads the saved model and classifies
   sample or custom email text.

## Setup & Usage

```bash
# 1. Clone the repo
git clone <your-repo-url>
cd phishing-detector

# 2. (Recommended) create a virtual environment
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate the dataset
python src/generate_dataset.py

# 5. Train and evaluate the model
python src/train_model.py

# 6. Try the model on custom email text
python src/predict_email.py
```

## Results

After training, `train_model.py` prints accuracy and a classification report
to the console and saves:
- `outputs/confusion_matrix.png` — visual confusion matrix
- `outputs/metrics_report.txt` — accuracy + precision/recall/F1 report
- `outputs/phishing_model.joblib` — trained model (reusable)
- `outputs/tfidf_vectorizer.joblib` — fitted TF-IDF vectorizer (reusable)

On the held-out test set, the model achieves high accuracy (~100% on this
dataset), correctly separating phishing emails (urgency language, suspicious
URLs, requests for sensitive data) from legitimate emails.

## Tech Stack

- Python 3
- scikit-learn (TF-IDF, Logistic Regression, evaluation metrics)
- pandas / numpy (data handling)
- matplotlib (confusion matrix visualization)
- joblib (model persistence)
