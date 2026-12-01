
import streamlit as st
import pandas as pd
import joblib
import re
from transformers import pipeline

# -----------------------------
# PAGE CONFIGURATION
# -----------------------------
st.set_page_config(
    page_title="UniAssist AI",
    page_icon="🎓",
    layout="wide"
)

# -----------------------------
# CUSTOM DESIGN
# -----------------------------
st.markdown("""
<style>
.stApp {
    background-color: #F5F7FB;
}
.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #142B45;
}
.subtitle {
    font-size: 17px;
    color: #64748B;
}
.result-box {
    background-color: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #E2E8F0;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# LOAD CLASSIFICATION MODEL
# -----------------------------
@st.cache_resource
def load_classifier():
    model = joblib.load("complaint_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer

# -----------------------------
# LOAD SENTIMENT MODEL
# -----------------------------
@st.cache_resource
def load_sentiment_model():
    return pipeline(
        "sentiment-analysis",
        model="cardiffnlp/twitter-roberta-base-sentiment-latest"
    )

# -----------------------------
# TEXT PREPROCESSING
# -----------------------------
def clean_text(text):
    text = str(text)
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# -----------------------------
# SIDEBAR NAVIGATION
# -----------------------------
st.sidebar.title("🎓 UniAssist AI")
page = st.sidebar.radio(
    "Navigation",
    ["Home", "AI Complaint Analyzer", "Model Dashboard", "About Project"]
)

st.sidebar.markdown("---")
st.sidebar.caption("AI-Based University Complaint Analysis")

# -----------------------------
# HOME PAGE
# -----------------------------
if page == "Home":

    st.markdown(
        '<div class="main-title">University Complaint Intelligence</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Smarter complaint analysis. Better student experiences.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    st.info(
        "UniAssist AI uses Natural Language Processing "
        "and machine learning to analyse university student complaints."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Classification Accuracy", "86.44%")
    col2.metric("Complaint Categories", "5")
    col3.metric("Training Complaints", "268")

    st.markdown("## What can this system do?")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("### 📝 Complaint Classification")
        st.write(
            "Automatically identifies whether a complaint concerns "
            "Academic, Administrative, Finance, Infrastructure, "
            "or Technical issues."
        )

    with c2:
        st.markdown("### 💬 Sentiment Analysis")
        st.write(
            "Estimates whether a complaint expresses Negative, "
            "Neutral, or Positive sentiment."
        )

    st.markdown("---")
    st.markdown("### Explore the system")
    st.write(
        "Choose **AI Complaint Analyzer** from the sidebar "
        "to test the trained models."
    )

# -----------------------------
# COMPLAINT ANALYZER
# -----------------------------
elif page == "AI Complaint Analyzer":

    st.title("📝 AI Complaint Analyzer")

    st.write(
        "Enter a university student complaint below. "
        "The AI system will predict its category and sentiment."
    )

    complaint = st.text_area(
        "Enter your complaint:",
        placeholder=(
            "Example: The university internet connection "
            "is very slow and unreliable."
        ),
        height=150
    )

    if st.button("🔍 Analyse Complaint", type="primary"):

        if not complaint.strip():
            st.warning("Please enter a complaint first.")

        else:
            try:
                with st.spinner("Analysing your complaint..."):

                    # Load classification model
                    classifier, vectorizer = load_classifier()

                    # Predict category
                    cleaned = clean_text(complaint)
                    complaint_vector = vectorizer.transform([cleaned])

                    predicted_category = classifier.predict(
                        complaint_vector
                    )[0]

                    category_confidence = None

                    if hasattr(classifier, "predict_proba"):
                        probabilities = classifier.predict_proba(
                            complaint_vector
                        )[0]
                        category_confidence = max(probabilities)

                    # Predict sentiment
                    sentiment_model = load_sentiment_model()

                    sentiment_result = sentiment_model(
                        complaint,
                        truncation=True
                    )[0]

                    predicted_sentiment = sentiment_result["label"]
                    sentiment_confidence = sentiment_result["score"]

                st.success("Complaint analysis completed!")

                st.markdown("## Analysis Results")

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("### 📂 Complaint Category")
                    st.subheader(predicted_category)

                    if category_confidence is not None:
                        st.write(
                            "Model probability: "
                            f"{category_confidence * 100:.2f}%"
                        )

                with col2:
                    st.markdown("### 💬 Predicted Sentiment")
                    st.subheader(predicted_sentiment.capitalize())

                    st.write(
                        "Sentiment confidence: "
                        f"{sentiment_confidence * 100:.2f}%"
                    )

                st.markdown("---")
                st.caption(
                    "Predictions are automated estimates and "
                    "should be reviewed by a human before "
                    "any university decision is made."
                )

            except Exception as error:
                st.error(
                    "The analysis could not be completed. "
                    "Please check that the model files and "
                    "required libraries are available."
                )
                st.exception(error)

# -----------------------------
# MODEL DASHBOARD
# -----------------------------
elif page == "Model Dashboard":

    st.title("📊 Model Performance Dashboard")

    st.write(
        "The following classification metrics were obtained "
        "during the project's evaluation on the test dataset."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy", "86.44%")
    col2.metric("Macro Precision", "89.73%")
    col3.metric("Macro Recall", "90.56%")

    col4, col5 = st.columns(2)

    col4.metric("Macro F1-score", "87.80%")
    col5.metric("Macro ROC-AUC", "99.59%")

    st.markdown("---")
    st.subheader("Training Dataset Distribution")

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

    st.bar_chart(
        category_data.set_index("Category")
    )

    st.markdown("---")
    st.subheader("Predicted Sentiment Distribution")

    sentiment_data = pd.DataFrame({
        "Sentiment": ["Negative", "Neutral", "Positive"],
        "Complaints": [189, 75, 4]
    })

    st.bar_chart(
        sentiment_data.set_index("Sentiment")
    )

    st.caption(
        "Sentiment counts are model-generated predictions "
        "for the 268 training complaints, not human-verified labels."
    )

    st.warning(
        "The test dataset contains only 59 complaints. "
        "Performance results should therefore be interpreted "
        "with caution. ROC-AUC is not the same as accuracy."
    )

# -----------------------------
# ABOUT PROJECT
# -----------------------------
elif page == "About Project":

    st.title("🎓 About the Project")

    st.markdown("### Project Title")

    st.write(
        "AI-Based University Complaint Classification "
        "and Sentiment Analysis Using Machine Learning"
    )

    st.markdown("### Research Question")

    st.write(
        "How effectively can Natural Language Processing "
        "and machine learning algorithms classify university "
        "student complaints into predefined categories "
        "and identify their sentiment polarity?"
    )

    st.markdown("### Technologies Used")

    st.write(
        "- Python and Google Colab\n"
        "- TF-IDF Feature Extraction\n"
        "- Logistic Regression\n"
        "- Hugging Face Transformers\n"
        "- RoBERTa Sentiment Analysis\n"
        "- Streamlit"
    )

    st.markdown("### Dataset")

    st.write(
        "University Students Complaints dataset"
    )

    st.markdown(
        "[View dataset on Hugging Face]"
        "(https://huggingface.co/datasets/"
        "alaminxpro/university-students-complaints)"
    )

    st.markdown("### Project Methodology")

    st.write(
        "The system cleans complaint text, converts it into "
        "numerical features using TF-IDF, classifies complaints "
        "using Logistic Regression, and estimates sentiment "
        "using a pretrained RoBERTa model."
    )

    st.markdown("---")
    st.write("University AI Project | Academic Year 2026–2027")
