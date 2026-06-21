"""
features.py
------------
Feature extraction for phishing email detection.

We extract two kinds of features:
1. TF-IDF text features from the email body+subject (captures wording patterns)
2. Hand-crafted features specific to phishing signals:
   - number of URLs
   - presence of suspicious/shortened domains
   - count of urgency keywords ("urgent", "immediately", "suspend", etc.)
   - count of money/reward keywords
   - whether the email asks for sensitive info (password, ssn, bank, etc.)
   - exclamation mark count
   - email length

These hand-crafted features are concatenated with the TF-IDF matrix
before being passed to the classifier.
"""

import re
import numpy as np
from scipy.sparse import hstack, csr_matrix

URL_REGEX = re.compile(r"https?://[^\s]+")

URGENCY_WORDS = [
    "urgent", "immediately", "suspend", "suspended", "verify", "now",
    "action required", "final notice", "expire", "expires", "locked",
    "limited", "confirm", "alert", "unauthorized", "act fast",
]

MONEY_WORDS = [
    "prize", "reward", "won", "winner", "claim", "refund", "free",
    "$", "bank account", "payment", "billing",
]

SENSITIVE_INFO_WORDS = [
    "password", "ssn", "social security", "bank details", "credit card",
    "account number", "pin", "login credentials",
]

SUSPICIOUS_TLDS = [".xyz", ".info", ".cc", ".co", ".top", ".club"]


def count_occurrences(text, word_list):
    text_lower = text.lower()
    return sum(text_lower.count(word) for word in word_list)


def extract_urls(text):
    return URL_REGEX.findall(text)


def has_suspicious_domain(urls):
    for url in urls:
        if any(tld in url.lower() for tld in SUSPICIOUS_TLDS):
            return 1
        # digits replacing letters e.g. payp4l, amaz0n
        if re.search(r"[a-z]+[0-9]+[a-z]*\.(com|net|org)", url.lower()):
            return 1
    return 0


def extract_handcrafted_features(emails):
    """
    emails: list of full email text (subject + body combined)
    returns: 2D numpy array of shape (n_samples, n_features)
    """
    feature_rows = []
    for text in emails:
        urls = extract_urls(text)
        num_urls = len(urls)
        suspicious_domain = has_suspicious_domain(urls)
        urgency_count = count_occurrences(text, URGENCY_WORDS)
        money_count = count_occurrences(text, MONEY_WORDS)
        sensitive_count = count_occurrences(text, SENSITIVE_INFO_WORDS)
        exclamation_count = text.count("!")
        length = len(text)

        feature_rows.append([
            num_urls,
            suspicious_domain,
            urgency_count,
            money_count,
            sensitive_count,
            exclamation_count,
            length,
        ])

    return np.array(feature_rows, dtype=float)


FEATURE_NAMES = [
    "num_urls",
    "suspicious_domain",
    "urgency_word_count",
    "money_word_count",
    "sensitive_info_word_count",
    "exclamation_count",
    "email_length",
]


def build_combined_features(tfidf_matrix, handcrafted_array):
    """Combine sparse TF-IDF matrix with dense handcrafted features."""
    handcrafted_sparse = csr_matrix(handcrafted_array)
    return hstack([tfidf_matrix, handcrafted_sparse])
