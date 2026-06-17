"""
spam_classifier.py — Naive Bayes Email Spam Classifier

This module provides the SpamClassifier class which handles:
- Downloading and caching the SMS Spam Collection dataset
- Text preprocessing (tokenization, stemming, stop-word removal)
- TF-IDF vectorization
- Training a Multinomial Naive Bayes model
- Evaluation with accuracy, precision, recall, F1-score, confusion matrix, ROC curve
- Real-time prediction on custom text
"""

import os
import re
import string
import requests
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
)
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DATASET_URL = (
    "https://raw.githubusercontent.com/justmarkham/DAT8/master/data/sms.tsv"
)
DATASET_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")
DATASET_CACHE_FILE = os.path.join(DATASET_CACHE_DIR, "sms_spam_dataset.tsv")


# ---------------------------------------------------------------------------
# SpamClassifier
# ---------------------------------------------------------------------------


class SpamClassifier:
    """Naive Bayes classifier for spam vs. ham text messages / emails.

    Workflow
    --------
    1. ``load_data()``   → download / cache the dataset
    2. ``train()``       → preprocess, vectorize, fit model
    3. ``evaluate()``    → compute metrics on the held-out test set
    4. ``predict(text)`` → classify new text in real-time
    """

    def __init__(self, test_size: float = 0.2, random_state: int = 42):
        """
        Parameters
        ----------
        test_size : float
            Fraction of data reserved for testing (default 20 %).
        random_state : int
            Seed for reproducible train/test splits.
        """
        self.test_size = test_size
        self.random_state = random_state

        # Will be set during training
        self.vectorizer: TfidfVectorizer | None = None
        self.model: MultinomialNB | None = None
        self.stemmer = PorterStemmer()

        # Raw & processed data
        self.df: pd.DataFrame | None = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

        # Metrics (populated after evaluate())
        self.metrics: dict = {}

        # Track training state
        self._is_trained = False

        # Ensure NLTK data is available
        self._download_nltk_data()

    # ------------------------------------------------------------------
    # NLTK bootstrap
    # ------------------------------------------------------------------

    @staticmethod
    def _download_nltk_data():
        """Download required NLTK datasets (stopwords, punkt) if missing."""
        for resource in ("stopwords", "punkt", "punkt_tab"):
            try:
                nltk.data.find(f"tokenize/{resource}" if "punkt" in resource else f"corpora/{resource}")
            except LookupError:
                nltk.download(resource, quiet=True)

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def load_data(self) -> pd.DataFrame:
        """Download the SMS Spam Collection dataset (or load from cache).

        Returns
        -------
        pd.DataFrame
            DataFrame with columns ``label`` and ``message``.
        """
        os.makedirs(DATASET_CACHE_DIR, exist_ok=True)

        if not os.path.exists(DATASET_CACHE_FILE):
            response = requests.get(DATASET_URL, timeout=30)
            response.raise_for_status()
            with open(DATASET_CACHE_FILE, "w", encoding="utf-8") as f:
                f.write(response.text)

        self.df = pd.read_csv(
            DATASET_CACHE_FILE,
            sep="\t",
            header=None,
            names=["label", "message"],
        )
        # Encode labels: ham → 0, spam → 1
        self.df["label_encoded"] = self.df["label"].map({"ham": 0, "spam": 1})
        return self.df

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------

    def _preprocess_text(self, text: str) -> str:
        """Clean and stem a single message.

        Steps
        -----
        1. Lowercase
        2. Remove non-alphabetic characters
        3. Tokenize
        4. Remove stop-words
        5. Stem each token
        """
        text = text.lower()
        text = re.sub(r"[^a-zA-Z]", " ", text)
        tokens = text.split()
        stop_words = set(stopwords.words("english"))
        tokens = [self.stemmer.stem(w) for w in tokens if w not in stop_words]
        return " ".join(tokens)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self) -> dict:
        """Preprocess the data, vectorize with TF-IDF, and fit a MultinomialNB model.

        Returns
        -------
        dict
            A dictionary with keys ``train_samples``, ``test_samples``,
            ``vocabulary_size``.
        """
        if self.df is None:
            self.load_data()

        # Apply preprocessing
        self.df["processed"] = self.df["message"].apply(self._preprocess_text)

        X = self.df["processed"]
        y = self.df["label_encoded"]

        # Train-test split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )

        # TF-IDF Vectorization
        self.vectorizer = TfidfVectorizer(max_features=5000)
        X_train_tfidf = self.vectorizer.fit_transform(self.X_train)
        self.X_test_tfidf = self.vectorizer.transform(self.X_test)

        # Multinomial Naive Bayes
        self.model = MultinomialNB(alpha=1.0)
        self.model.fit(X_train_tfidf, self.y_train)

        self._is_trained = True

        return {
            "train_samples": X_train_tfidf.shape[0],
            "test_samples": self.X_test_tfidf.shape[0],
            "vocabulary_size": len(self.vectorizer.vocabulary_),
        }

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self) -> dict:
        """Evaluate the trained model on the test set.

        Returns
        -------
        dict
            Contains ``accuracy``, ``precision``, ``recall``, ``f1``,
            ``confusion_matrix``, ``classification_report``,
            ``roc_fpr``, ``roc_tpr``, ``roc_auc``.
        """
        if not self._is_trained:
            raise RuntimeError("Model has not been trained yet. Call train() first.")

        y_pred = self.model.predict(self.X_test_tfidf)
        y_prob = self.model.predict_proba(self.X_test_tfidf)[:, 1]

        fpr, tpr, _ = roc_curve(self.y_test, y_prob)
        roc_auc_val = auc(fpr, tpr)

        self.metrics = {
            "accuracy": accuracy_score(self.y_test, y_pred),
            "precision": precision_score(self.y_test, y_pred),
            "recall": recall_score(self.y_test, y_pred),
            "f1": f1_score(self.y_test, y_pred),
            "confusion_matrix": confusion_matrix(self.y_test, y_pred),
            "classification_report": classification_report(
                self.y_test, y_pred, target_names=["Ham", "Spam"]
            ),
            "roc_fpr": fpr,
            "roc_tpr": tpr,
            "roc_auc": roc_auc_val,
            "y_test": self.y_test,
            "y_pred": y_pred,
            "y_prob": y_prob,
        }
        return self.metrics

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, text: str) -> dict:
        """Classify a single piece of text.

        Parameters
        ----------
        text : str
            The email / message body to classify.

        Returns
        -------
        dict
            ``label`` (str), ``spam_probability`` (float),
            ``ham_probability`` (float), ``is_spam`` (bool).
        """
        if not self._is_trained:
            raise RuntimeError("Model has not been trained yet. Call train() first.")

        processed = self._preprocess_text(text)
        tfidf = self.vectorizer.transform([processed])
        prediction = self.model.predict(tfidf)[0]
        probabilities = self.model.predict_proba(tfidf)[0]

        return {
            "label": "Spam" if prediction == 1 else "Ham",
            "spam_probability": float(probabilities[1]),
            "ham_probability": float(probabilities[0]),
            "is_spam": bool(prediction == 1),
        }

    # ------------------------------------------------------------------
    # Dataset statistics
    # ------------------------------------------------------------------

    def get_dataset_stats(self) -> dict:
        """Return summary statistics about the loaded dataset.

        Returns
        -------
        dict
            Total count, spam count, ham count, spam percentage, etc.
        """
        if self.df is None:
            raise RuntimeError("Dataset not loaded. Call load_data() first.")

        total = len(self.df)
        spam_count = int((self.df["label"] == "spam").sum())
        ham_count = int((self.df["label"] == "ham").sum())

        return {
            "total_messages": total,
            "spam_count": spam_count,
            "ham_count": ham_count,
            "spam_percentage": round(spam_count / total * 100, 2),
            "ham_percentage": round(ham_count / total * 100, 2),
            "avg_message_length": round(self.df["message"].str.len().mean(), 1),
            "max_message_length": int(self.df["message"].str.len().max()),
        }

    # ------------------------------------------------------------------
    # Feature importance (top spam / ham words)
    # ------------------------------------------------------------------

    def get_top_features(self, n: int = 20) -> dict:
        """Return the top-*n* most indicative words for spam and ham.

        Returns
        -------
        dict
            Keys ``spam_words`` and ``ham_words``, each a list of
            ``(word, weight)`` tuples.
        """
        if not self._is_trained:
            raise RuntimeError("Model has not been trained yet. Call train() first.")

        feature_names = np.array(self.vectorizer.get_feature_names_out())
        log_prob_spam = self.model.feature_log_prob_[1]
        log_prob_ham = self.model.feature_log_prob_[0]

        # Difference in log probabilities → higher = more spammy
        diff = log_prob_spam - log_prob_ham

        top_spam_idx = diff.argsort()[-n:][::-1]
        top_ham_idx = diff.argsort()[:n]

        return {
            "spam_words": [
                (feature_names[i], float(diff[i])) for i in top_spam_idx
            ],
            "ham_words": [
                (feature_names[i], float(diff[i])) for i in top_ham_idx
            ],
        }

    @property
    def is_trained(self) -> bool:
        """Whether the model has been trained."""
        return self._is_trained
