# Intelligent Email Spam Filtering System using Naive Bayes in Python

This project implements a machine learning system to classify emails as **Spam** or **Ham** (legitimate) using a **Naive Bayes** model. It includes a beautiful, interactive **Streamlit dashboard** that trains and evaluates the model, reports performance metrics (Accuracy, Precision, Recall, F1-score, Confusion Matrix), and connects in real-time to a user's email inbox using secure IMAP connections to fetch and classify recent emails.

## User Review Required

> [!IMPORTANT]
> **Email Access (IMAP) & Security**
> - For Gmail, users must enable **IMAP** in their Gmail settings and generate an **App Password** (OAuth is complex and requires verifying a GCP project, whereas App Passwords work instantly).
> - All credentials entered in the UI are kept **strictly in-memory** using Streamlit session state and are **never saved to disk or transmitted to any third party**.
> - If you deploy this to a cloud host (like Streamlit Community Cloud), the connection between your browser, the hosted app, and the email provider's IMAP server remains encrypted (SSL/TLS).

> [!NOTE]
> **Dataset Selection**
> We will use the standard **SMS Spam Collection Dataset** (from the UCI ML Repository, fetched via a reliable GitHub mirror) to train the model. This dataset contains over 5,500 labeled messages and is perfect for building a fast, lightweight Naive Bayes model.

## Open Questions

- Do you have a Gmail account, or do you use another provider (like Outlook, Yahoo, or a custom domain)?
- Would you like the classifier to have a feature to "retrain" on-the-fly when you label an email as a false positive or false negative? (We have planned this feature in the proposed components).

---

## Proposed Changes

We will create a fresh set of Python files in the workspace directory `k:\CYBER SECURITY LAB\email spam detection`.

### 1. Machine Learning Component

#### [NEW] [spam_classifier.py](file:///k:/CYBER%20SECURITY%20LAB/email%20spam%20detection/spam_classifier.py)
A module containing the `SpamClassifier` class. It will handle:
- Downloading and caching the spam dataset.
- Tokenization, cleaning, and preprocessing (stemming, lowercasing, stop-word removal using `nltk` or `sklearn` build-ins).
- Vectorization using TF-IDF (`TfidfVectorizer`).
- Model training using `MultinomialNB`.
- Model evaluation: computing Accuracy, Precision, Recall, F1-score, and the Confusion Matrix.
- Real-time classification: predicting whether custom text is Spam/Ham along with the probability.

### 2. Email Connection Component

#### [NEW] [email_fetcher.py](file:///k:/CYBER%20SECURITY%20LAB/email%20spam%20detection/email_fetcher.py)
A module containing the `EmailFetcher` class. It will handle:
- Connecting to IMAP mail servers (Gmail, Outlook, Yahoo, or Custom).
- Logging in securely using credentials provided in the Streamlit UI.
- Fetching the latest *N* emails from the Inbox or another folder.
- Extracting the Subject, Sender, Date, and text Body (handling multipart messages and HTML decoding).

### 3. Web UI & Dashboard Component

#### [NEW] [app.py](file:///k:/CYBER%20SECURITY%20LAB/email%20spam%20detection/app.py)
The main entrypoint. A modern Streamlit app containing three main views/tabs:
- **Tab 1: Model Training & Evaluation:** Shows training status, model metrics, interactive charts (Confusion Matrix, ROC Curve, word clouds of Spam vs. Ham).
- **Tab 2: Real-time Spam Filter:** Simple text box to test custom text.
- **Tab 3: Real-time Email Inbox:** Secure credentials form, fetcher configuration, a table of fetched emails with predictions and confidence scores, and a detailed email viewer.
- **Side Panel/Footer: Cloud Deployment Guide:** Easy instructions for the user to push this project to GitHub and deploy it for free on Streamlit Community Cloud.

### 4. Configuration & Dependencies

#### [NEW] [requirements.txt](file:///k:/CYBER%20SECURITY%20LAB/email%20spam%20detection/requirements.txt)
Lists all python packages required for deployment:
- `streamlit`
- `scikit-learn`
- `pandas`
- `numpy`
- `matplotlib`
- `seaborn`
- `nltk`
- `requests`

---

## Verification Plan

### Automated Tests
We will write a quick integration test script `test_classifier.py` to:
1. Download the dataset and train the classifier.
2. Assert that accuracy is high (typically >95% for Naive Bayes on this dataset).
3. Validate that a test spam message and a test ham message are correctly classified.

Command:
```bash
python test_classifier.py
```

### Manual Verification
1. Run the Streamlit app locally:
   ```bash
   streamlit run app.py
   ```
2. Verify that the model trains and displays all metrics (Confusion Matrix, accuracy, precision).
3. Enter test emails manually to confirm the classifier works.
4. Input email credentials (using a test account or app password) and verify the app can fetch, display, and classify real emails in real-time.
