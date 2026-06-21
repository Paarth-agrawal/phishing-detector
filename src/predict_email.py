"""
predict_email.py
------------------
Quick demo script: loads the trained model and classifies a sample email
(or your own custom text) as Phishing or Safe.

Run:
    python src/predict_email.py
"""

import os
import joblib
from features import extract_handcrafted_features, build_combined_features

OUTPUT_DIR = "outputs"


def load_artifacts():
    model = joblib.load(os.path.join(OUTPUT_DIR, "phishing_model.joblib"))
    vectorizer = joblib.load(os.path.join(OUTPUT_DIR, "tfidf_vectorizer.joblib"))
    return model, vectorizer


def predict(text, model, vectorizer):
    tfidf_features = vectorizer.transform([text])
    hand_features = extract_handcrafted_features([text])
    combined = build_combined_features(tfidf_features, hand_features)

    prediction = model.predict(combined)[0]
    probability = model.predict_proba(combined)[0]

    label = "PHISHING" if prediction == 1 else "SAFE"
    confidence = probability[prediction] * 100
    return label, confidence


def main():
    model, vectorizer = load_artifacts()

    sample_emails = [
        "Urgent: Your account has been suspended. Click here to verify "
        "your identity immediately: http://secure-login-verify.com/account/123",

        "Hi team, just a reminder that our meeting has been moved to 3 PM "
        "tomorrow. Let me know if that works for everyone.",
    ]

    print("Sample predictions:\n")
    for email in sample_emails:
        label, confidence = predict(email, model, vectorizer)
        print(f"Email: {email[:80]}...")
        print(f"  -> Prediction: {label} (confidence: {confidence:.1f}%)\n")

    # Try your own email text:
    print("Try your own email below (or press Enter to skip):")
    custom = input("> ")
    if custom.strip():
        label, confidence = predict(custom, model, vectorizer)
        print(f"\nPrediction: {label} (confidence: {confidence:.1f}%)")


if __name__ == "__main__":
    main()
