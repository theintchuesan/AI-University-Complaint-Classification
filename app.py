
import re
from datetime import datetime

import joblib
import pandas as pd
import streamlit as st
from transformers import pipeline


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="UniAssist AI | Complaint Intelligence",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Main background */
.stApp {
    background: linear-gradient(
        135deg,
        #EAF1F8 0%,
        #DCE8F2 50%,
        #EDF4F8 100%
    );
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #10243A;
}

section[data-testid="stSidebar"] * {
    color: #FFFFFF;
}

/* Hero */
.hero {
    background: linear-gradient(
        120deg,
        #10243A 0%,
        #174B65 55%,
        #087F83 100%
    );
    padding: 45px 40px;
    border-radius: 22px;
    color: #FFFFFF;
    margin-bottom: 30px;
    animation: fadeIn 0.8s ease;
    box-shadow: 0 12px 30px rgba(16, 36, 58, 0.20);
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: 39px;
    font-weight: 800;
    margin-bottom: 15px;
}

.hero p {
    color: #E2F1F5 !important;
    font-size: 16px;
    line-height: 1.8;
}

/* Metric cards */
.metric-card {
    background: #FFFFFF;
    border: 1px solid #C9D9E7;
    border-radius: 16px;
    padding: 22px;
    box-shadow: 0 6px 18px rgba(16, 36, 58, 0.09);
    transition: all 0.25s ease;
    animation: fadeIn 0.7s ease;
}

.metric-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 12px 24px rgba(16, 36, 58, 0.15);
}

.metric-label {
    color: #64748B;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #10243A;
    font-size: 29px;
    font-weight: 800;
    margin-top: 7px;
}

/* Result cards */
.result-card {
    background: #FFFFFF;
    border: 1px solid #C9D9E7;
    border-radius: 18px;
    padding: 24px;
    animation: slideUp 0.6s ease;
    box-shadow: 0 7px 20px rgba(15, 35, 55, 0.09);
}

.result-label {
    color: #64748B;
    font-size: 13px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.result-value {
    color: #0F766E;
    font-size: 25px;
    font-weight: 800;
    margin-top: 12px;
}

/* Headings */
.section-heading {
    color: #10243A;
    font-size: 23px;
    font-weight: 800;
    margin-top: 24px;
    margin-bottom: 14px;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(100deg, #087F83, #0D9488);
    color: white;
    border: none;
    border-radius: 11px;
    padding: 0.65rem 1.2rem;
    font-weight: 700;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background: #075E63;
    color: white;
    transform: translateY(-2px);
}

/* Input */
textarea {
    border-radius: 12px !important;
}

/* Footer */
.footer {
    text-align: center;
    color: #64748B;
    font-size: 12px;
    padding: 25px;
}

/* Animations */
@keyframes fadeIn {
    from {
        opacity: 0;
        transform: translateY(12px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes slideUp {
    from {
        opacity: 0;
        transform: translateY(22px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOAD EXISTING AI MODELS
# =====================================================

@st.cache_resource
def load_classifier():

    model = joblib.load("complaint_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")

    return model, vectorizer


@st.cache_resource
def load_sentiment_model():

    sentiment = pipeline(
        "sentiment-analysis",
        model="cardiffnlp/twitter-roberta-base-sentiment-latest"
    )

    return sentiment


# =====================================================
# 4. TEXT PREPROCESSING
# =====================================================

def clean_text(text):

    text = str(text)
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()

    return text


# =====================================================
# 5. SESSION HISTORY
# =====================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "complaint_input" not in st.session_state:
    st.session_state.complaint_input = ""


# =====================================================
# 6. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("# 🎓 UniAssist AI")

    st.caption("UNIVERSITY COMPLAINT INTELLIGENCE")

    st.markdown("---")

    page = st.radio(
        "MAIN MENU",
        [
            "Home",
            "AI Complaint Analyzer",
            "Dashboard",
            "Analysis History",
            "About Project"
        ]
    )

    st.markdown("---")

    st.markdown("### AI SYSTEM STATUS")

    st.success("Application is running")

    st.caption(
        "Powered by Logistic Regression and RoBERTa"
    )

    st.markdown("---")

    st.caption("Academic Project | 2026–2027")


# =====================================================
# 7. HOME PAGE
# =====================================================

if page == "Home":

    st.markdown("""
    <div class="hero">
        <h1>Your Voice. Our Intelligence.</h1>
        <p>
            An intelligent university complaint management
            platform powered by Natural Language Processing
            and Machine Learning.
        </p>
        <p>
            Automatically classify student complaints,
            understand sentiment, and support better
            university decision-making.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">Project Overview</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        ("86.44%", "Classification Accuracy"),
        ("5", "Complaint Categories"),
        ("268", "Training Complaints"),
        ("3", "Sentiment Classes")
    ]

    for col, (value, label) in zip(
        [c1, c2, c3, c4], metrics
    ):

        with col:

            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">What Makes UniAssist AI Useful?</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns(2)

    with left:

        st.markdown("""
        <div class="metric-card">
            <h3>📂 Complaint Classification</h3>
            <p>
                Uses your trained Logistic Regression model
                to identify the category of a student complaint.
            </p>
            <p>
                Academic · Administrative · Finance ·
                Infrastructure · Technical
            </p>
        </div>
        """, unsafe_allow_html=True)

    with right:

        st.markdown("""
        <div class="metric-card">
            <h3>💬 Sentiment Analysis</h3>
            <p>
                Uses a pretrained RoBERTa model to estimate
                whether a complaint expresses negative,
                neutral, or positive sentiment.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")

    st.info(
        "Choose AI Complaint Analyzer in the sidebar "
        "to test the machine-learning models."
    )


# =====================================================
# 8. AI COMPLAINT ANALYZER
# =====================================================

elif page == "AI Complaint Analyzer":

    st.title("✦ AI Complaint Analyzer")

    st.write(
        "Enter a student complaint and let the AI models analyse it."
    )

    examples = {
        "Choose an example": "",
        "Infrastructure example":
            "The classrooms are poorly maintained and "
            "the air conditioning is not working.",

        "Technical example":
            "The university internet connection is very "
            "slow and unreliable.",

        "Academic example":
            "The lecturer does not explain the course "
            "material clearly.",

        "Finance example":
            "My tuition payment has not been updated "
            "in the university system.",

        "Administrative example":
            "I have been waiting for my registration "
            "documents for several weeks."
    }

    selected_example = st.selectbox(
        "Try an example complaint",
        list(examples.keys())
    )

    if st.button("Use selected example"):

        if selected_example != "Choose an example":

            st.session_state.complaint_input = examples[
                selected_example
            ]

            st.rerun()

    complaint = st.text_area(
        "Describe your university complaint",
        key="complaint_input",
        height=160,
        placeholder="Write your complaint here..."
    )

    st.caption(
        "Your complaint will be analysed by the "
        "classification model and sentiment model."
    )

    if st.button(
        "✦ Analyse Complaint",
        type="primary",
        use_container_width=True
    ):

        if not complaint.strip():

            st.warning("Please enter a complaint first.")

        elif not clean_text(complaint):

            st.warning(
                "Please enter a complaint containing English text."
            )

        else:

            try:

                with st.spinner(
                    "AI is analysing your complaint..."
                ):

                    classifier, vectorizer = load_classifier()

                    sentiment_model = load_sentiment_model()

                    cleaned = clean_text(complaint)

                    complaint_vector = vectorizer.transform(
                        [cleaned]
                    )

                    predicted_category = classifier.predict(
                        complaint_vector
                    )[0]

                    category_confidence = None

                    if hasattr(classifier, "predict_proba"):

                        probabilities = classifier.predict_proba(
                            complaint_vector
                        )[0]

                        category_confidence = float(
                            max(probabilities)
                        )

                    sentiment_result = sentiment_model(
                        complaint,
                        truncation=True
                    )[0]

                    predicted_sentiment = (
                        sentiment_result["label"]
                    )

                    sentiment_confidence = float(
                        sentiment_result["score"]
                    )

                # Save result in session history

                result = {
                    "Date": datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    "Complaint": complaint,
                    "Category": predicted_category,
                    "Sentiment": predicted_sentiment.capitalize(),
                    "Sentiment Confidence": sentiment_confidence
                }

                st.session_state.history.insert(0, result)

                st.markdown("---")

                st.success(
                    "Analysis completed successfully!"
                )

                st.markdown(
                    '<div class="section-heading">AI Analysis Results</div>',
                    unsafe_allow_html=True
                )

                col1, col2 = st.columns(2)

                with col1:

                    st.markdown(f"""
                    <div class="result-card">
                        <div class="result-label">
                            Predicted Category
                        </div>
                        <div class="result-value">
                            📂 {predicted_category}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    if category_confidence is not None:

                        st.write(
                            f"Model probability: "
                            f"{category_confidence * 100:.2f}%"
                        )

                with col2:

                    st.markdown(f"""
                    <div class="result-card">
                        <div class="result-label">
                            Predicted Sentiment
                        </div>
                        <div class="result-value">
                            💬 {predicted_sentiment.capitalize()}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    st.write(
                        f"Sentiment confidence: "
                        f"{sentiment_confidence * 100:.2f}%"
                    )

                st.markdown("---")

                st.markdown("### Submitted Complaint")

                st.info(complaint)

                st.caption(
                    "These are automated predictions. "
                    "They are estimates and should be reviewed "
                    "by a human before any university decision."
                )

            except Exception as error:

                st.error(
                    "The analysis could not be completed."
                )

                st.exception(error)


# =====================================================
# 9. DASHBOARD
# =====================================================

elif page == "Dashboard":

    st.title("📊 AI Performance Dashboard")

    st.write(
        "Explore the classification performance "
        "and dataset statistics of the research project."
    )

    st.markdown(
        '<div class="section-heading">Model Performance</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Accuracy", "86.44%")
    c2.metric("Macro Precision", "89.73%")
    c3.metric("Macro Recall", "90.56%")

    c4, c5 = st.columns(2)

    c4.metric("Macro F1-score", "87.80%")
    c5.metric("Macro ROC-AUC", "99.59%")

    st.caption(
        "Classification metrics are from the 59-record test set. "
        "ROC-AUC is not the same as accuracy."
    )

    st.markdown("---")

    category_data = pd.DataFrame({
        "Category": [
            "Infrastructure",
            "Technical",
            "Academic",
            "Finance",
            "Administrative"
        ],
        "Complaints": [114, 58, 43, 29, 24]
    })

    sentiment_data = pd.DataFrame({
        "Sentiment": [
            "Negative",
            "Neutral",
            "Positive"
        ],
        "Complaints": [189, 75, 4]
    })

    left, right = st.columns(2)

    with left:

        st.markdown("### Complaint Category Distribution")

        st.bar_chart(
            category_data.set_index("Category"),
            horizontal=True
        )

        st.caption(
            "Distribution of the 268 cleaned training complaints."
        )

    with right:

        st.markdown("### Predicted Sentiment Distribution")

        st.bar_chart(
            sentiment_data.set_index("Sentiment")
        )

        st.caption(
            "RoBERTa predictions for the 268 training complaints. "
            "These are not human-verified sentiment labels."
        )

    st.markdown("---")

    st.markdown("### Dataset Summary")

    st.dataframe(
        category_data,
        use_container_width=True,
        hide_index=True
    )

    st.warning(
        "The test dataset contains only 59 complaints. "
        "Performance results should be interpreted with caution."
    )


# =====================================================
# 10. ANALYSIS HISTORY
# =====================================================

elif page == "Analysis History":

    st.title("🕒 Complaint Analysis History")

    st.write(
        "Review complaints analysed during your current session."
    )

    history = st.session_state.history

    if history:

        history_df = pd.DataFrame(history)

        st.metric(
            "Total Analyses",
            len(history_df)
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="⬇ Download History as CSV",
            data=csv,
            file_name="uniassist_analysis_history.csv",
            mime="text/csv"
        )

        if st.button("Clear Analysis History"):

            st.session_state.history = []

            st.rerun()

    else:

        st.info(
            "No complaints have been analysed in this session yet. "
            "Go to AI Complaint Analyzer to get started."
        )


# =====================================================
# 11. ABOUT PROJECT
# =====================================================

elif page == "About Project":

    st.title("🎓 About UniAssist AI")

    st.markdown("""
    <div class="hero">
        <h1>AI-Based University Complaint Classification</h1>
        <p>
            Using Natural Language Processing and Machine Learning
            to classify university complaints and estimate sentiment.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Research Question")

    st.write(
        "How effectively can Natural Language Processing "
        "and machine learning algorithms classify university "
        "student complaints into predefined categories "
        "and identify their sentiment polarity?"
    )

    st.markdown("### Research Objectives")

    st.write("""
    - Preprocess student complaint text.
    - Extract features using TF-IDF.
    - Classify complaints using Logistic Regression.
    - Estimate sentiment using a pretrained RoBERTa model.
    - Evaluate model performance using standard metrics.
    """)

    st.markdown("### Technologies")

    st.write("""
    - Python
    - Google Colab
    - Scikit-learn
    - TF-IDF
    - Logistic Regression
    - Hugging Face Transformers
    - RoBERTa
    - PyTorch
    - Streamlit
    """)

    st.markdown("### Dataset")

    st.markdown(
        "[University Students Complaints Dataset on Hugging Face]"
        "(https://huggingface.co/datasets/"
        "alaminxpro/university-students-complaints)"
    )

    st.markdown("### Project Methodology")

    st.write(
        "The project preprocesses complaint descriptions, "
        "transforms them into numerical representations using "
        "TF-IDF, and classifies them using Logistic Regression. "
        "A pretrained RoBERTa model is used separately "
        "to estimate sentiment polarity."
    )

    st.markdown("### GitHub Repository")

    st.markdown(
        "[View Project Source Code]"
        "(https://github.com/theintchuesan/"
        "AI-University-Complaint-Classification)"
    )

    st.markdown("---")

    st.write("**Academic Project | 2026–2027**")


# =====================================================
# 12. FOOTER
# =====================================================

st.markdown("---")

st.markdown("""
<div class="footer">
    <b>UniAssist AI</b><br>
    Intelligent University Complaint Analysis<br>
    Built with Python, Machine Learning and NLP<br>
    Academic Project | 2026–2027
</div>
""", unsafe_allow_html=True)
