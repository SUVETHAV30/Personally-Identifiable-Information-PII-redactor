"""
app.py — Intelligent Email Spam Filtering Dashboard

A premium Streamlit dashboard with three tabs:
  1. Model Training & Evaluation
  2. Real-time Spam Filter (custom text)
  3. Real-time Email Inbox (IMAP-based)
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from wordcloud import WordCloud

from spam_classifier import SpamClassifier

# Lazy import — email_fetcher may not be needed if the user
# never opens Tab 3
def _get_email_fetcher():
    from email_fetcher import EmailFetcher
    return EmailFetcher

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="🛡️ SpamShield AI — Email Spam Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — premium dark theme with glassmorphism
# ---------------------------------------------------------------------------

st.markdown(
    """
<style>
/* ---------- Google Fonts ---------- */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ---------- Root variables ---------- */
:root {
    --bg-primary: #0a0e1a;
    --bg-secondary: #111827;
    --bg-card: rgba(17, 24, 39, 0.7);
    --border-glass: rgba(255, 255, 255, 0.08);
    --text-primary: #f1f5f9;
    --text-secondary: #94a3b8;
    --accent-gradient: linear-gradient(135deg, #6366f1, #8b5cf6, #a855f7);
    --accent-blue: #6366f1;
    --accent-purple: #a855f7;
    --accent-green: #22c55e;
    --accent-red: #ef4444;
    --accent-amber: #f59e0b;
    --shadow-glass: 0 8px 32px rgba(0,0,0,0.3);
}

/* ---------- Global overrides ---------- */
html, body, [data-testid="stAppViewContainer"] {
    font-family: 'Inter', sans-serif !important;
}

[data-testid="stAppViewContainer"] {
    background: var(--bg-primary) !important;
}

[data-testid="stSidebar"] {
    background: var(--bg-secondary) !important;
    border-right: 1px solid var(--border-glass);
}

/* ---------- Metric card styling ---------- */
[data-testid="stMetric"] {
    background: var(--bg-card);
    backdrop-filter: blur(12px);
    border: 1px solid var(--border-glass);
    border-radius: 16px;
    padding: 1.2rem 1.5rem;
    box-shadow: var(--shadow-glass);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 40px rgba(99, 102, 241, 0.15);
}
[data-testid="stMetricLabel"] {
    color: var(--text-secondary) !important;
    font-weight: 500 !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    font-size: 0.75rem !important;
}
[data-testid="stMetricValue"] {
    color: var(--text-primary) !important;
    font-weight: 700 !important;
}

/* ---------- Tabs ---------- */
button[data-baseweb="tab"] {
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    letter-spacing: 0.02em;
    padding: 0.8rem 1.5rem !important;
    border-radius: 12px 12px 0 0 !important;
    transition: all 0.3s ease !important;
}
button[data-baseweb="tab"]:hover {
    color: var(--accent-purple) !important;
}

/* ---------- Buttons ---------- */
.stButton > button {
    background: var(--accent-gradient) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    padding: 0.6rem 2rem !important;
    font-family: 'Inter', sans-serif !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 15px rgba(99, 102, 241, 0.3) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(99, 102, 241, 0.45) !important;
}

/* ---------- Text inputs ---------- */
.stTextInput input, .stTextArea textarea, .stSelectbox select {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-glass) !important;
    border-radius: 12px !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', sans-serif !important;
}

/* ---------- Expander ---------- */
.streamlit-expanderHeader {
    background: var(--bg-card) !important;
    border-radius: 12px !important;
    border: 1px solid var(--border-glass) !important;
    font-weight: 600 !important;
}

/* ---------- Dataframe ---------- */
[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
}

/* ---------- Hero heading ---------- */
.hero-title {
    font-size: 2.6rem;
    font-weight: 800;
    background: var(--accent-gradient);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.2rem;
    line-height: 1.2;
}
.hero-subtitle {
    color: var(--text-secondary);
    font-size: 1.1rem;
    font-weight: 400;
    margin-bottom: 2rem;
}

/* ---------- Glass card wrapper ---------- */
.glass-card {
    background: var(--bg-card);
    backdrop-filter: blur(12px);
    border: 1px solid var(--border-glass);
    border-radius: 20px;
    padding: 2rem;
    box-shadow: var(--shadow-glass);
    margin-bottom: 1.5rem;
}

/* ---------- Spam/Ham badge ---------- */
.spam-badge {
    display: inline-block;
    padding: 0.35rem 1rem;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.85rem;
    letter-spacing: 0.04em;
}
.spam-badge.spam {
    background: rgba(239, 68, 68, 0.15);
    color: #ef4444;
    border: 1px solid rgba(239, 68, 68, 0.3);
}
.spam-badge.ham {
    background: rgba(34, 197, 94, 0.15);
    color: #22c55e;
    border: 1px solid rgba(34, 197, 94, 0.3);
}

/* ---------- Probability bar ---------- */
.prob-bar-container {
    background: rgba(255,255,255,0.05);
    border-radius: 999px;
    height: 12px;
    overflow: hidden;
    margin: 0.5rem 0;
}
.prob-bar-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.6s ease;
}
.prob-bar-fill.spam {
    background: linear-gradient(90deg, #ef4444, #f97316);
}
.prob-bar-fill.ham {
    background: linear-gradient(90deg, #22c55e, #06b6d4);
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Session-state initialisation
# ---------------------------------------------------------------------------

if "classifier" not in st.session_state:
    st.session_state.classifier = SpamClassifier()
if "trained" not in st.session_state:
    st.session_state.trained = False
if "metrics" not in st.session_state:
    st.session_state.metrics = None
if "train_info" not in st.session_state:
    st.session_state.train_info = None


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown('<p class="hero-title" style="font-size:1.8rem;">🛡️ SpamShield AI</p>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("#### ⚙️ Model Configuration")
    test_size = st.slider("Test split ratio", 0.1, 0.4, 0.2, 0.05)
    st.session_state.classifier.test_size = test_size

    st.markdown("---")
    st.markdown("#### 📖 Quick Guide")
    st.markdown(
        """
1. Go to **Model Training** tab
2. Click **Train Model** to start
3. View metrics & visualisations
4. Switch to **Spam Filter** to test
5. Or connect your **Email Inbox**
"""
    )

    st.markdown("---")
    st.markdown(
        """
<div style="text-align:center; color:#64748b; font-size:0.8rem;">
    Built with ❤️ using<br>
    <strong>Naive Bayes + TF-IDF</strong><br>
    Powered by Streamlit
</div>
""",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown(
    """
<div style="text-align:center; padding: 1rem 0 0.5rem;">
    <p class="hero-title">🛡️ SpamShield AI</p>
    <p class="hero-subtitle">Intelligent Email Spam Detection powered by Machine Learning</p>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab1, tab2, tab3 = st.tabs(
    ["📊 Model Training & Evaluation", "🔍 Real-time Spam Filter", "📧 Email Inbox"]
)


# ===================================================================
# TAB 1 — Model Training & Evaluation
# ===================================================================

with tab1:
    col_train, col_status = st.columns([2, 1])

    with col_train:
        st.markdown("### 🚀 Train the Spam Classifier")
        st.markdown(
            "Click the button below to download the SMS Spam dataset, preprocess it, "
            "and train a **Multinomial Naive Bayes** model with **TF-IDF** features."
        )
        train_btn = st.button("⚡ Train Model", use_container_width=True)

    with col_status:
        if st.session_state.trained:
            st.success("✅ Model is trained and ready!")
        else:
            st.info("⏳ Model not trained yet")

    # -- Training logic --
    if train_btn:
        clf = st.session_state.classifier
        with st.spinner("📥 Downloading dataset…"):
            clf.load_data()
        with st.spinner("🧠 Training model…"):
            train_info = clf.train()
        with st.spinner("📈 Evaluating model…"):
            metrics = clf.evaluate()

        st.session_state.trained = True
        st.session_state.train_info = train_info
        st.session_state.metrics = metrics
        st.rerun()

    # -- If trained, show everything --
    if st.session_state.trained:
        clf = st.session_state.classifier
        metrics = st.session_state.metrics
        train_info = st.session_state.train_info

        st.markdown("---")

        # ---- Dataset Overview ----
        stats = clf.get_dataset_stats()
        st.markdown("### 📋 Dataset Overview")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Messages", f"{stats['total_messages']:,}")
        c2.metric("Ham Messages", f"{stats['ham_count']:,}")
        c3.metric("Spam Messages", f"{stats['spam_count']:,}")
        c4.metric("Spam Ratio", f"{stats['spam_percentage']}%")

        st.markdown("---")

        # ---- Performance Metrics ----
        st.markdown("### 🎯 Model Performance")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
        m2.metric("Precision", f"{metrics['precision']:.2%}")
        m3.metric("Recall", f"{metrics['recall']:.2%}")
        m4.metric("F1-Score", f"{metrics['f1']:.2%}")

        st.markdown("---")

        # ---- Charts row ----
        st.markdown("### 📊 Visualisations")
        viz_col1, viz_col2 = st.columns(2)

        # -- Confusion Matrix (Plotly) --
        with viz_col1:
            st.markdown("#### Confusion Matrix")
            cm = metrics["confusion_matrix"]
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm,
                    x=["Predicted Ham", "Predicted Spam"],
                    y=["Actual Ham", "Actual Spam"],
                    colorscale=[
                        [0, "#1e1b4b"],
                        [0.5, "#6366f1"],
                        [1, "#a855f7"],
                    ],
                    text=cm,
                    texttemplate="%{text}",
                    textfont=dict(size=20, color="white"),
                    hoverinfo="z",
                    showscale=False,
                )
            )
            fig_cm.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter", color="#f1f5f9"),
                margin=dict(l=0, r=0, t=10, b=0),
                height=350,
                xaxis=dict(side="bottom"),
            )
            st.plotly_chart(fig_cm, use_container_width=True)

        # -- ROC Curve (Plotly) --
        with viz_col2:
            st.markdown("#### ROC Curve")
            fig_roc = go.Figure()
            fig_roc.add_trace(
                go.Scatter(
                    x=metrics["roc_fpr"],
                    y=metrics["roc_tpr"],
                    mode="lines",
                    name=f'AUC = {metrics["roc_auc"]:.4f}',
                    line=dict(color="#a855f7", width=3),
                    fill="tozeroy",
                    fillcolor="rgba(168, 85, 247, 0.1)",
                )
            )
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Random",
                    line=dict(color="#475569", width=1, dash="dash"),
                )
            )
            fig_roc.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter", color="#f1f5f9"),
                legend=dict(x=0.55, y=0.1, bgcolor="rgba(0,0,0,0)"),
                margin=dict(l=0, r=0, t=10, b=0),
                height=350,
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
            )
            st.plotly_chart(fig_roc, use_container_width=True)

        # -- Word Clouds --
        st.markdown("---")
        st.markdown("### ☁️ Word Clouds")
        wc_col1, wc_col2 = st.columns(2)

        with wc_col1:
            st.markdown("#### 🟢 Ham (Legitimate) Words")
            ham_text = " ".join(clf.df[clf.df["label"] == "ham"]["processed"].dropna())
            if ham_text.strip():
                wc_ham = WordCloud(
                    width=600,
                    height=300,
                    background_color=None,
                    mode="RGBA",
                    colormap="Greens",
                    max_words=120,
                    contour_width=0,
                ).generate(ham_text)
                fig_wc_ham, ax_wc_ham = plt.subplots(figsize=(8, 4))
                fig_wc_ham.patch.set_alpha(0)
                ax_wc_ham.imshow(wc_ham, interpolation="bilinear")
                ax_wc_ham.axis("off")
                st.pyplot(fig_wc_ham)
            else:
                st.info("Not enough ham text to generate a word cloud.")

        with wc_col2:
            st.markdown("#### 🔴 Spam Words")
            spam_text = " ".join(clf.df[clf.df["label"] == "spam"]["processed"].dropna())
            if spam_text.strip():
                wc_spam = WordCloud(
                    width=600,
                    height=300,
                    background_color=None,
                    mode="RGBA",
                    colormap="Reds",
                    max_words=120,
                    contour_width=0,
                ).generate(spam_text)
                fig_wc_spam, ax_wc_spam = plt.subplots(figsize=(8, 4))
                fig_wc_spam.patch.set_alpha(0)
                ax_wc_spam.imshow(wc_spam, interpolation="bilinear")
                ax_wc_spam.axis("off")
                st.pyplot(fig_wc_spam)
            else:
                st.info("Not enough spam text to generate a word cloud.")

        # -- Distribution chart --
        st.markdown("---")
        st.markdown("### 📊 Dataset Distribution")
        dist_col1, dist_col2 = st.columns(2)

        with dist_col1:
            fig_dist = go.Figure(
                data=[
                    go.Pie(
                        labels=["Ham", "Spam"],
                        values=[stats["ham_count"], stats["spam_count"]],
                        hole=0.55,
                        marker=dict(colors=["#22c55e", "#ef4444"]),
                        textinfo="label+percent",
                        textfont=dict(size=14, color="white"),
                    )
                ]
            )
            fig_dist.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter", color="#f1f5f9"),
                margin=dict(l=0, r=0, t=10, b=0),
                height=300,
                showlegend=False,
            )
            st.plotly_chart(fig_dist, use_container_width=True)

        with dist_col2:
            # Message length distribution
            st.markdown("#### Message Length Distribution")
            ham_lengths = clf.df[clf.df["label"] == "ham"]["message"].str.len()
            spam_lengths = clf.df[clf.df["label"] == "spam"]["message"].str.len()

            fig_len = go.Figure()
            fig_len.add_trace(
                go.Histogram(
                    x=ham_lengths,
                    name="Ham",
                    marker_color="#22c55e",
                    opacity=0.7,
                    nbinsx=50,
                )
            )
            fig_len.add_trace(
                go.Histogram(
                    x=spam_lengths,
                    name="Spam",
                    marker_color="#ef4444",
                    opacity=0.7,
                    nbinsx=50,
                )
            )
            fig_len.update_layout(
                barmode="overlay",
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter", color="#f1f5f9"),
                margin=dict(l=0, r=0, t=10, b=0),
                height=300,
                xaxis_title="Character Length",
                yaxis_title="Count",
                legend=dict(x=0.75, y=0.95, bgcolor="rgba(0,0,0,0)"),
            )
            st.plotly_chart(fig_len, use_container_width=True)

        # -- Top features --
        st.markdown("---")
        st.markdown("### 🏷️ Top Discriminative Words")
        features = clf.get_top_features(15)

        feat_col1, feat_col2 = st.columns(2)
        with feat_col1:
            st.markdown("#### 🔴 Most Spammy Words")
            spam_words_df = pd.DataFrame(
                features["spam_words"], columns=["Word", "Weight"]
            )
            fig_sw = go.Figure(
                go.Bar(
                    x=spam_words_df["Weight"],
                    y=spam_words_df["Word"],
                    orientation="h",
                    marker=dict(
                        color=spam_words_df["Weight"],
                        colorscale=[[0, "#f97316"], [1, "#ef4444"]],
                    ),
                )
            )
            fig_sw.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter", color="#f1f5f9"),
                margin=dict(l=0, r=0, t=10, b=0),
                height=400,
                yaxis=dict(autorange="reversed"),
                xaxis_title="Log-Probability Difference",
            )
            st.plotly_chart(fig_sw, use_container_width=True)

        with feat_col2:
            st.markdown("#### 🟢 Most Ham-like Words")
            ham_words_df = pd.DataFrame(
                features["ham_words"], columns=["Word", "Weight"]
            )
            fig_hw = go.Figure(
                go.Bar(
                    x=ham_words_df["Weight"].abs(),
                    y=ham_words_df["Word"],
                    orientation="h",
                    marker=dict(
                        color=ham_words_df["Weight"].abs(),
                        colorscale=[[0, "#06b6d4"], [1, "#22c55e"]],
                    ),
                )
            )
            fig_hw.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter", color="#f1f5f9"),
                margin=dict(l=0, r=0, t=10, b=0),
                height=400,
                yaxis=dict(autorange="reversed"),
                xaxis_title="|Log-Probability Difference|",
            )
            st.plotly_chart(fig_hw, use_container_width=True)

        # -- Classification report --
        with st.expander("📄 Full Classification Report"):
            st.code(metrics["classification_report"], language="text")

        with st.expander("🔧 Training Details"):
            st.json(
                {
                    "Training samples": train_info["train_samples"],
                    "Test samples": train_info["test_samples"],
                    "Vocabulary size": train_info["vocabulary_size"],
                    "Test split ratio": clf.test_size,
                    "Algorithm": "Multinomial Naive Bayes",
                    "Vectorizer": "TF-IDF (max 5000 features)",
                }
            )


# ===================================================================
# TAB 2 — Real-time Spam Filter
# ===================================================================

with tab2:
    st.markdown("### 🔍 Real-time Spam Filter")
    st.markdown(
        "Enter any email or message text below and the trained model will classify it instantly."
    )

    if not st.session_state.trained:
        st.warning("⚠️ Please train the model first (Tab 1) before using the filter.")
    else:
        user_text = st.text_area(
            "✉️ Paste email / message text here:",
            height=180,
            placeholder="e.g. Congratulations! You've won a $1000 Walmart gift card. Click here to claim now...",
        )

        if st.button("🔎 Classify", use_container_width=True):
            if user_text.strip():
                result = st.session_state.classifier.predict(user_text)

                st.markdown("---")
                res_col1, res_col2 = st.columns([1, 2])

                with res_col1:
                    badge_class = "spam" if result["is_spam"] else "ham"
                    badge_label = result["label"].upper()
                    emoji = "🚨" if result["is_spam"] else "✅"
                    st.markdown(
                        f"""
<div style="text-align:center; padding: 2rem;">
    <div style="font-size: 4rem;">{emoji}</div>
    <div class="spam-badge {badge_class}" style="font-size:1.4rem; margin-top:1rem;">
        {badge_label}
    </div>
</div>
""",
                        unsafe_allow_html=True,
                    )

                with res_col2:
                    st.markdown("#### 📊 Confidence Scores")

                    spam_pct = result["spam_probability"] * 100
                    ham_pct = result["ham_probability"] * 100

                    st.markdown(f"**Spam probability:** `{spam_pct:.1f}%`")
                    st.markdown(
                        f"""
<div class="prob-bar-container">
    <div class="prob-bar-fill spam" style="width:{spam_pct}%;"></div>
</div>
""",
                        unsafe_allow_html=True,
                    )

                    st.markdown(f"**Ham probability:** `{ham_pct:.1f}%`")
                    st.markdown(
                        f"""
<div class="prob-bar-container">
    <div class="prob-bar-fill ham" style="width:{ham_pct}%;"></div>
</div>
""",
                        unsafe_allow_html=True,
                    )

            else:
                st.warning("Please enter some text to classify.")

        # -- Example spam messages --
        st.markdown("---")
        st.markdown("#### 💡 Try these examples")
        examples = {
            "🚨 Typical Spam": "WINNER!! As a valued network customer you have been selected to receive a £900 prize reward! To claim call 09061701461. Claim code KL341. Valid 12 hours only.",
            "✅ Normal Message": "Hey, are you coming to the meeting tomorrow? Let me know if you need a ride.",
            "🚨 Phishing Attempt": "URGENT: Your bank account has been compromised. Click this link immediately to verify your identity and secure your funds: http://suspicious-link.com",
            "✅ Casual Chat": "Thanks for dinner last night! The pasta was amazing. Let's do it again sometime soon.",
        }
        for label, text in examples.items():
            with st.expander(label):
                st.text(text)
                if st.button(f"Classify this", key=f"ex_{label}"):
                    result = st.session_state.classifier.predict(text)
                    badge_class = "spam" if result["is_spam"] else "ham"
                    emoji = "🚨" if result["is_spam"] else "✅"
                    st.markdown(
                        f'{emoji} **{result["label"]}** — Spam: `{result["spam_probability"]:.1%}` | Ham: `{result["ham_probability"]:.1%}`'
                    )


# ===================================================================
# TAB 3 — Email Inbox
# ===================================================================

with tab3:
    st.markdown("### 📧 Real-time Email Inbox Scanner")
    st.markdown(
        "Connect securely to your email inbox and scan recent messages for spam using the trained model."
    )

    if not st.session_state.trained:
        st.warning("⚠️ Please train the model first (Tab 1) before scanning your inbox.")
    else:
        st.markdown(
            """
> **🔒 Security Notice**  
> Your credentials are kept **strictly in-memory** and are **never saved to disk or sent to any third party**.  
> For Gmail, use an [App Password](https://support.google.com/accounts/answer/185833) (not your regular password).
"""
        )

        with st.expander("🔧 Connection Settings", expanded=True):
            conn_col1, conn_col2 = st.columns(2)

            with conn_col1:
                provider = st.selectbox(
                    "Email Provider",
                    ["Gmail", "Outlook", "Yahoo", "Custom"],
                    index=0,
                )
                email_address = st.text_input("📧 Email Address", placeholder="you@gmail.com")

            with conn_col2:
                password = st.text_input("🔑 Password / App Password", type="password")
                email_count = st.slider("Number of emails to fetch", 5, 50, 20)

            custom_host = None
            custom_port = None
            if provider == "Custom":
                cc1, cc2 = st.columns(2)
                with cc1:
                    custom_host = st.text_input("IMAP Host", placeholder="imap.example.com")
                with cc2:
                    custom_port = st.number_input("IMAP Port", value=993, step=1)

        fetch_btn = st.button("📥 Fetch & Scan Emails", use_container_width=True)

        if fetch_btn:
            if not email_address or not password:
                st.error("Please enter your email address and password.")
            else:
                EmailFetcher = _get_email_fetcher()
                fetcher = EmailFetcher(
                    provider=provider,
                    email_address=email_address,
                    password=password,
                    host=custom_host,
                    port=int(custom_port) if custom_port else None,
                )

                with st.spinner("🔌 Connecting to mail server…"):
                    success, msg = fetcher.connect()

                if not success:
                    st.error(f"❌ Connection failed: {msg}")
                else:
                    st.success(f"✅ {msg}")

                    with st.spinner(f"📬 Fetching {email_count} emails…"):
                        emails = fetcher.fetch_emails(folder="INBOX", count=email_count)

                    fetcher.disconnect()

                    if not emails:
                        st.info("No emails found in the selected folder.")
                    else:
                        st.markdown(f"### 📬 Scanned {len(emails)} Emails")

                        # Classify each email
                        clf = st.session_state.classifier
                        results = []
                        for em in emails:
                            text = f"{em.get('subject', '')} {em.get('body', '')}"
                            pred = clf.predict(text)
                            results.append(
                                {
                                    "Status": "🚨 SPAM" if pred["is_spam"] else "✅ HAM",
                                    "Confidence": f"{max(pred['spam_probability'], pred['ham_probability']):.1%}",
                                    "From": em.get("from", "Unknown"),
                                    "Subject": em.get("subject", "(no subject)"),
                                    "Date": em.get("date", ""),
                                    "Spam %": pred["spam_probability"],
                                    "Body Preview": (em.get("body", "")[:120] + "…")
                                    if len(em.get("body", "")) > 120
                                    else em.get("body", ""),
                                }
                            )

                        results_df = pd.DataFrame(results)

                        # Summary metrics
                        spam_count = sum(1 for r in results if "SPAM" in r["Status"])
                        ham_count = len(results) - spam_count

                        sc1, sc2, sc3 = st.columns(3)
                        sc1.metric("Total Emails", len(results))
                        sc2.metric("🟢 Legitimate", ham_count)
                        sc3.metric("🔴 Spam Detected", spam_count)

                        st.markdown("---")

                        # Display table
                        display_df = results_df[
                            ["Status", "Confidence", "From", "Subject", "Date"]
                        ]
                        st.dataframe(
                            display_df,
                            use_container_width=True,
                            height=400,
                        )

                        # Detail view
                        st.markdown("---")
                        st.markdown("### 📖 Email Details")
                        for i, r in enumerate(results):
                            with st.expander(
                                f"{r['Status']} | {r['Subject'][:60]}"
                            ):
                                st.markdown(f"**From:** {r['From']}")
                                st.markdown(f"**Date:** {r['Date']}")
                                st.markdown(f"**Spam Probability:** `{r['Spam %']:.1%}`")
                                st.markdown("**Body:**")
                                st.text(results[i].get("Body Preview", ""))


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.markdown("---")
st.markdown(
    """
<div style="text-align:center; padding:1.5rem 0; color:#64748b; font-size:0.85rem;">
    <strong>🛡️ SpamShield AI</strong> — Intelligent Email Spam Detection<br>
    Built with Streamlit • scikit-learn • Naive Bayes + TF-IDF<br>
    <span style="color:#475569;">All email credentials are kept in-memory only. Nothing is saved to disk.</span>
</div>
""",
    unsafe_allow_html=True,
)
