import re

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle

# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------
st.set_page_config(
    page_title="BioPaper AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = "dataset/processed_dataset.csv"

# ------------------------------------------------------------
# CSS
# ------------------------------------------------------------
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: #f7f9fc;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}
.hero {
    padding: 2rem 2.2rem;
    border-radius: 22px;
    background: linear-gradient(135deg, #0f172a, #1e3a5f);
    color: white;
    margin-bottom: 1.5rem;
}
.hero h1 {
    font-size: 2.6rem;
    margin: 0;
}
.hero p {
    font-size: 1.05rem;
    opacity: .88;
    margin-top: .5rem;
}
.card {
    background: white;
    border: 1px solid #e7ebf0;
    border-radius: 16px;
    padding: 1.15rem 1.25rem;
    margin-bottom: 1rem;
    box-shadow: 0 4px 14px rgba(15,23,42,.04);
}
.paper-title {
    font-size: 1.12rem;
    font-weight: 700;
    line-height: 1.35;
}
.muted {
    color: #64748b;
    font-size: .88rem;
}
.badge {
    display: inline-block;
    padding: .22rem .55rem;
    border-radius: 999px;
    background: #eef2ff;
    color: #4338ca;
    font-size: .78rem;
    margin: .12rem;
}
.section-title {
    font-size: 1.55rem;
    font-weight: 750;
    margin: 1rem 0 .8rem;
}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------
# DATA & ARTIFACT LOADERS
# ------------------------------------------------------------
@st.cache_data
def load_data():
    try:
        df = pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        df = pd.read_csv("processed_dataset.csv")

    for c in ["title", "abstract", "keywords", "major_topic", "journal",
              "research_type", "doi", "month_year", "pmid", "processed_text"]:
        if c not in df.columns:
            df[c] = ""
        df[c] = df[c].fillna("").astype(str)
    return df

@st.cache_resource
def load_ml_models():
    svm_model = None
    label_encoder = None
    try:
        with open("models/svm_classifier.pkl", "rb") as f:
            svm_model = pickle.load(f)
        with open("models/label_encoder.pkl", "rb") as f:
            label_encoder = pickle.load(f)
    except FileNotFoundError:
        pass
    return svm_model, label_encoder

@st.cache_resource
def build_search_index(texts):
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=5000,
    )
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix

df = load_data()
vectorizer, tfidf_matrix = build_search_index(df["processed_text"].tolist())
svm_model, label_encoder = load_ml_models()

# ------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------
def clean_query(q):
    q = q.lower()
    q = re.sub(r"[^a-z0-9\s-]", " ", q)
    return re.sub(r"\s+", " ", q).strip()

def search_papers(query, top_k=5, topic_filter="All"):
    q = clean_query(query)
    if not q:
        return pd.DataFrame()

    qv = vectorizer.transform([q])
    scores = cosine_similarity(qv, tfidf_matrix).ravel()

    if topic_filter != "All":
        allowed = df["major_topic"].eq(topic_filter).to_numpy()
        scores[~allowed] = -1

    idx = np.argsort(scores)[::-1]
    idx = [i for i in idx if scores[i] > 0][:top_k]

    result = df.iloc[idx].copy()
    result["similarity"] = scores[idx]

    # Predict topic using SVM if available
    if svm_model is not None and label_encoder is not None:
        sub_matrix = tfidf_matrix[idx]
        preds = svm_model.predict(sub_matrix)
        probs = svm_model.predict_proba(sub_matrix)
        predicted_topics = [label_encoder.inverse_transform([p])[0] for p in preds]
        confidences = [float(probs[i].max()) for i in range(len(preds))]
        result["predicted_topic"] = predicted_topics
        result["confidence"] = confidences
    else:
        result["predicted_topic"] = result["major_topic"]
        result["confidence"] = 1.0

    return result

def extract_keywords_fn(text, n=8):
    if not text:
        return []
    vec = TfidfVectorizer(
        stop_words="english",
        max_features=1000,
    )
    try:
        x = vec.fit_transform([text])
        vals = x.toarray()[0]
        terms = np.array(vec.get_feature_names_out())
        order = vals.argsort()[::-1]
        return terms[order[:n]].tolist()
    except Exception:
        return []

@st.cache_data
def trend_data():
    x = df.copy()
    x["year"] = pd.to_numeric(
        x["month_year"].str.extract(r"(\d{4})")[0], errors="coerce"
    )
    return x

# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🔬 BioPaper AI")
    st.caption("Biomedical Research Paper Recommendation System")
    page = st.radio(
        "Navigate",
        ["Search", "Research Trends", "About"],
        index=0,
    )
    st.divider()
    st.caption(f"Dataset: {len(df):,} processed papers")
    st.caption("TF-IDF • Cosine Similarity • SVM Classifier")

# ------------------------------------------------------------
# HERO
# ------------------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>🔬 BioPaper AI</h1>
    <p>Intelligent biomedical research discovery, recommendation and classification.</p>
</div>
""", unsafe_allow_html=True)

# ============================================================
# SEARCH
# ============================================================
if page == "Search":
    st.markdown('<div class="section-title">Find relevant research papers</div>',
                unsafe_allow_html=True)

    c1, c2, c3 = st.columns([5, 1.3, 1.5])
    with c1:
        query = st.text_input(
            "Research query",
            placeholder="Try: cancer detection using deep learning",
            label_visibility="collapsed",
        )
    with c2:
        top_k = st.selectbox("Results", [3, 5, 10], index=1)
    with c3:
        topics = ["All"] + sorted(
            [x for x in df["major_topic"].unique() if x and x != "Unknown"]
        )
        topic = st.selectbox("Topic", topics, index=0)

    search = st.button("🔍 Search Papers", type="primary", use_container_width=True)

    if search:
        if not query.strip():
            st.warning("Enter a research topic first.")
        else:
            with st.spinner("Searching the biomedical literature..."):
                results = search_papers(query, top_k, topic)
            st.session_state["results"] = results
            st.session_state["query"] = query

    results = st.session_state.get("results", pd.DataFrame())

    if not results.empty:
        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Results", len(results))
        m2.metric("Top Similarity", f"{results.iloc[0]['similarity']:.3f}")
        m3.metric(
            "Predicted Domain",
            results.iloc[0]["predicted_topic"] if results.iloc[0]["predicted_topic"] != "Unknown"
            else "Unknown",
        )

        st.markdown("### 📄 Recommended Papers")

        for rank, (_, row) in enumerate(results.iterrows(), 1):
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown(
                f'<div class="paper-title">{rank}. {row["title"]}</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<span class="muted">{row["journal"]} • {row["month_year"]} • '
                f'PMID: {row["pmid"]}</span>',
                unsafe_allow_html=True,
            )

            a, b, c = st.columns(3)
            a.metric("Similarity Score", f"{row['similarity']:.3f}")
            b.metric("Predicted Domain (SVM)", f"{row['predicted_topic']}")
            c.metric("SVM Confidence", f"{row['confidence']:.0%}")

            with st.expander("Abstract & details"):
                st.write(row["abstract"])
                kws = row["keywords"]
                if not kws or kws == "nan":
                    kws_list = extract_keywords_fn(row["processed_text"])
                else:
                    kws_list = [x.strip() for x in re.split(r"[;,|]", kws) if x.strip()]
                if kws_list:
                    st.markdown(
                        "**Keywords:** " +
                        " ".join(f'<span class="badge">{k}</span>' for k in kws_list[:8]),
                        unsafe_allow_html=True,
                    )
                if row["doi"]:
                    st.caption(f"DOI: {row['doi']}")
            st.markdown("</div>", unsafe_allow_html=True)

# ============================================================
# TRENDS
# ============================================================
elif page == "Research Trends":
    st.markdown("### 📈 Research Trends")
    x = trend_data()

    yearly = x.dropna(subset=["year"]).groupby("year").size()
    st.markdown("#### Papers published by year")
    st.line_chart(yearly)

    st.markdown("#### Research topics")
    topic_counts = (
        x.loc[x["major_topic"] != "Unknown", "major_topic"]
        .value_counts()
        .head(15)
    )
    st.bar_chart(topic_counts)

    st.markdown("#### Research-type distribution")
    type_counts = x["research_type"].value_counts().head(15)
    st.bar_chart(type_counts)

# ============================================================
# ABOUT
# ============================================================
else:
    st.markdown("### ℹ️ About BioPaper AI")
    st.write(
        "BioPaper AI is a biomedical research-paper discovery interface "
        "built around Information Retrieval (IR) and Support Vector Machine (SVM) classification."
    )

    a, b, c = st.columns(3)
    a.metric("Processed Papers", f"{len(df):,}")
    b.metric("TF-IDF Features", "5,000 max")
    c.metric("Search & ML Engine", "Cosine Similarity + SVM")

    st.markdown("""
    **Core Features:**

    - **Information Retrieval**: Inverted index & TF-IDF Cosine Similarity paper matching
    - **Machine Learning**: Support Vector Machine (SVM) biomedical domain classification & confidence estimation
    - **Keyword Extraction**: Automatic extraction of high-weight TF-IDF terms
    - **Research Trends**: Visual trend analysis across topics and publication years
    """)
