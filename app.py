"""
app.py — Resume NLP System (Streamlit)
"""

import os
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from cleaner import ResumeCleaner
from preprocessor import ResumePreprocessor
from classifier import ResumeClassifier
from matcher import ResumeMatcher
from jd_generator import JobDescriptionGenerator

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Resume NLP",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .metric-card {
        background: var(--secondary-background-color);
        border-radius: 10px;
        padding: 16px 20px;
        text-align: center;
        margin: 4px 0;
    }
    .metric-value { font-size: 1.8rem; font-weight: 800; color: #6c63ff; }
    .metric-label { font-size: 0.82rem; color: grey; margin-top: 4px; }

    .badge {
        display: inline-block;
        padding: 5px 12px;
        border-radius: 16px;
        background: #6c63ff;
        color: white;
        font-weight: 700;
        font-size: 0.95rem;
        margin: 3px;
    }

    .jd-block {
        background: var(--secondary-background-color);
        border-left: 4px solid #6c63ff;
        border-radius: 0 8px 8px 0;
        padding: 16px 20px;
        font-family: monospace;
        font-size: 0.86rem;
        line-height: 1.7;
        white-space: pre-wrap;
    }

    #MainMenu { visibility: hidden; }
    footer     { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_pipeline():
    df = _load_dataframe()

    cleaner = ResumeCleaner()
    preproc = ResumePreprocessor()

    if "cleaned" not in df.columns:
        df["cleaned"] = cleaner.clean_series(df["Resume"])

    if "processed_resume" not in df.columns:
        df["processed_resume"] = preproc.process_series(df["cleaned"])

    df = df[df["processed_resume"].str.len() > 10].reset_index(drop=True)

    classifier = ResumeClassifier(max_features=10_000)
    classifier.fit(df, text_col="processed_resume", label_col="Category")

    matcher = ResumeMatcher(max_features=10_000)
    matcher.fit(df, text_col="processed_resume")

    generator = JobDescriptionGenerator()

    return {
        "cleaner": cleaner,
        "preprocessor": preproc,
        "classifier": classifier,
        "matcher": matcher,
        "generator": generator,
        "df": df,
    }


def _load_dataframe():
    for path in ["ResumeDataSet.csv", "../ResumeDataSet.csv", "data/ResumeDataSet.csv"]:
        if os.path.exists(path):
            df = pd.read_csv(path)
            if {"Category", "Resume"}.issubset(df.columns):
                return df.dropna(subset=["Category", "Resume"]).reset_index(drop=True)

    return pd.DataFrame({
        "Category": (["Data Science"] * 3 + ["Java Developer"] * 3 +
                     ["Web Designing"] * 3 + ["Python Developer"] * 3 +
                     ["DevOps Engineer"] * 3 + ["Testing"] * 2),
        "Resume": [
            "Data scientist 5 years Python machine learning TensorFlow deep learning NLP pandas sklearn",
            "ML engineer PyTorch deep learning neural networks NLP AWS MLOps model deployment",
            "Data analyst SQL Tableau Power BI Python statistics A/B testing dashboards",
            "Java developer 6 years Spring Boot microservices REST Kafka Docker Kubernetes PostgreSQL",
            "Senior Java Spring Cloud distributed systems MySQL Redis Docker CI/CD Jenkins",
            "Backend Java Spring MVC Hibernate JPA Oracle Gradle JUnit integration testing",
            "Frontend React JavaScript TypeScript HTML CSS Redux responsive webpack",
            "Full stack React Node Express MongoDB REST GraphQL Docker AWS deployment",
            "UI UX designer Figma Adobe XD user research prototyping Vue CSS",
            "Python Django REST API PostgreSQL Redis Celery Docker AWS authentication",
            "Python Flask FastAPI async SQLAlchemy PostgreSQL Redis Docker",
            "Backend Python microservices Kafka MongoDB Docker Kubernetes CI/CD",
            "DevOps Docker Kubernetes Jenkins Terraform Ansible AWS EKS Prometheus Grafana",
            "Cloud AWS Azure GCP Terraform CloudFormation Lambda RDS IAM security",
            "Platform Kubernetes Helm Istio GitOps ArgoCD infrastructure Linux bash",
            "QA Selenium Python pytest Cucumber JIRA Postman regression API testing",
            "SDET Java Selenium BDD Gherkin JMeter performance testing CI/CD",
        ],
    })


def _classify(text, pipeline):
    cleaned = pipeline["cleaner"].clean(text)
    processed = pipeline["preprocessor"].process(cleaned)
    top_k = pipeline["classifier"].predict_topk(processed, k=5)
    return {
        "category": top_k[0]["category"],
        "score": top_k[0]["score"],
        "top_k": top_k,
        "cleaned": cleaned,
        "processed": processed,
    }


with st.sidebar:
    st.markdown("## 📄 Resume NLP")
    st.markdown("---")
    page = st.radio(
        "Navigation",
        ["🏠 Home", "🤖 Classifier", "📝 JD Generator", "📊 EDA"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**Stack:** NLTK · TF-IDF · Cosine · Streamlit")

with st.spinner("Building pipeline…"):
    pipeline = load_pipeline()

df = pipeline["df"]
STOP_WORDS = pipeline["preprocessor"]._stopwords

if page == "🏠 Home":
    st.title("📄 Resume NLP System")
    st.markdown(
        "An NLP pipeline that **classifies** resumes, **matches** them to job "
        "descriptions, and **generates** JDs — built step-by-step with NLTK and TF-IDF."
    )
    st.markdown("---")

    c1, c2, c3 = st.columns(3)
    for col, val, label in [
        (c1, f"{len(df):,}", "Resumes loaded"),
        (c2, str(df["Category"].nunique()), "Job categories"),
        (c3, "TF-IDF + Cosine", "Model"),
    ]:
        col.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{val}</div>
            <div class="metric-label">{label}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Pipeline steps")
    st.markdown("""
| Step | File | What it does |
|------|------|--------------|
| 1 | `cleaner.py` | Remove emails, phones, URLs, special characters |
| 2 | `preprocessor.py` | word_tokenize → stop-word removal → lemmatise (NLTK) |
| 3 | `vectorizer.py` | Bag-of-N-grams with CountVectorizer |
| 4 | `classifier.py` | TF-IDF centroids + cosine similarity (no sklearn model) |
| 5 | `matcher.py` | Rank resumes by cosine similarity to a JD |
| 6 | `jd_generator.py` | Rule-based job description generator |
""")

elif page == "🤖 Classifier":
    st.header("Resume Classifier")
    st.markdown("Paste a resume — the system predicts its job category using cosine similarity to TF-IDF category centroids.")

    text_in = st.text_area("Resume text", height=220)

    if st.button("Classify", type="primary", use_container_width=True):
        if len(text_in.strip()) < 20:
            st.warning("Please enter at least 20 characters.")
        else:
            with st.spinner("Classifying…"):
                result = _classify(text_in, pipeline)

            st.markdown("---")
            col_a, col_b = st.columns([2, 3])

            with col_a:
                st.markdown("#### Predicted category")
                st.markdown(f'<span class="badge">🏷 {result["category"]}</span>', unsafe_allow_html=True)
                st.markdown(f"**Similarity score:** `{result['score']*100:.1f}%`")
                st.progress(min(result["score"], 1.0))

            with col_b:
                st.markdown("#### Top 5 matches")
                for item in result["top_k"]:
                    pct = item["score"] * 100
                    st.markdown(f"{item['category']} — **{pct:.1f}%**")
                    st.progress(min(item["score"], 1.0))


elif page == "📝 JD Generator":
    st.header("Job Description Generator")

    resume_in = st.text_area("Resume text", height=200)

    if st.button("Generate JD", type="primary", use_container_width=True):
        if len(resume_in.strip()) < 20:
            st.warning("Please enter a longer resume.")
        else:
            clf_result = _classify(resume_in, pipeline)
            gen = pipeline["generator"]
            jd_out = gen.generate_from_resume(resume_in, category=clf_result["category"])

            st.success(f"Generated for category: **{clf_result['category']}**")
            st.markdown(f'<div class="jd-block">{jd_out}</div>', unsafe_allow_html=True)

elif page == "📊 EDA":
    st.header("EDA Dashboard")

    tab1, tab2, tab3 = st.tabs(["Category distribution", "Text length", "Top keywords"])

    with tab1:
        dist = df["Category"].value_counts()
        fig, ax = plt.subplots(figsize=(11, 6))
        sns.barplot(x=dist.values, y=dist.index, ax=ax)
        st.pyplot(fig)

    with tab2:
        df["char_len"] = df["Resume"].fillna("").apply(len)
        df["word_count"] = df["Resume"].fillna("").apply(lambda t: len(t.split()))

        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        axes[0].hist(df["char_len"], bins=40)
        axes[1].hist(df["word_count"], bins=40)
        st.pyplot(fig)

    with tab3:
        cat = st.selectbox("Select category", sorted(df["Category"].unique()))
        tokens = " ".join(df[df["Category"] == cat]["Resume"].fillna("")).lower().split()
        tokens = [t for t in tokens if t.isalpha() and t not in STOP_WORDS]
        top20 = Counter(tokens).most_common(20)

        if top20:
            words, freqs = zip(*top20)
            fig, ax = plt.subplots(figsize=(11, 4))
            ax.bar(words, freqs)
            st.pyplot(fig)