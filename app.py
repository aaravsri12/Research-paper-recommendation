import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Research Paper Recommendation System", page_icon="🔬", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.main .stMarkdown, .main .stMarkdown p, .main .stMarkdown li { color: #f1f5f9 !important; }
.main .stMarkdown h1, .main .stMarkdown h2, .main .stMarkdown h3, .main .stMarkdown h4 { color: #ffffff !important; }
.hero { padding: 1.6rem 2rem; border-radius: 18px; background: linear-gradient(135deg, #0f172a, #1e3a5f); color: white; margin-bottom: 1.5rem; }
.hero h1, .hero p { color: white !important; }
.paper-card { background: #ffffff; color: #111827; border: 1px solid #e5e7eb; border-radius: 16px; padding: 1.15rem 1.25rem; margin-bottom: 1rem; }
.paper-card * { color: #111827 !important; }
.paper-title { color: #111827 !important; font-size: 1.08rem; font-weight: 700; }
.small-muted { color: #64748b !important; font-size: 0.86rem; }
.badge { display: inline-block; padding: .22rem .55rem; border-radius: 999px; background: #eef2ff; color: #4338ca !important; font-size: .78rem; margin: .12rem; }
.about-text, .about-text * { color: #f1f5f9 !important; }
[data-testid="stMetricLabel"] { color: #f1f5f9 !important; }
[data-testid="stMetricValue"] { color: #f1f5f9 !important; }
[data-testid="stExpander"] * { color: #f1f5f9 !important; }
.stButton > button { border-radius: 9px; }
</style>
""", unsafe_allow_html=True)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "processed_dataset.csv"

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        st.error("processed_dataset.csv was not found. Keep the CSV in the same folder as app.py.")
        st.stop()
    data = pd.read_csv(DATA_PATH)
    required_columns = ["title", "abstract", "journal", "month_year", "keywords", "major_topic", "pmid", "doi", "research_type", "processed_text"]
    for column in required_columns:
        if column not in data.columns:
            data[column] = ""
        data[column] = data[column].fillna("").astype(str)
    return data

df = load_data()

@st.cache_resource
def build_search_index(texts):
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000, ngram_range=(1, 2), min_df=2)
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix

vectorizer, tfidf_matrix = build_search_index(df["processed_text"].tolist())

def clean_query(query):
    query = query.lower()
    query = re.sub(r"[^a-z0-9\s-]", " ", query)
    return re.sub(r"\s+", " ", query).strip()

def extract_keywords(text, n=8):
    text = clean_query(text)
    if not text:
        return []
    words = [word for word in text.split() if len(word) > 3]
    return list(dict.fromkeys(words))[:n]

def search_papers(query, top_k=5, topic_filter="All"):
    query = clean_query(query)
    if not query:
        return pd.DataFrame()
    query_vector = vectorizer.transform([query])
    scores = cosine_similarity(query_vector, tfidf_matrix).ravel()
    if topic_filter != "All":
        allowed = df["major_topic"].str.lower().eq(topic_filter.lower()).to_numpy()
        scores[~allowed] = -1
    ranked_indices = np.argsort(scores)[::-1]
    ranked_indices = [i for i in ranked_indices if scores[i] > 0][:top_k]
    if not ranked_indices:
        return pd.DataFrame()
    results = df.iloc[ranked_indices].copy()
    results["similarity"] = scores[ranked_indices]
    return results

def show_paper(rank, row):
    title = row["title"] or "Untitled Paper"
    journal = row["journal"] or "Journal not available"
    year = row["month_year"] or "Date not available"
    pmid = row["pmid"] or "Not available"
    topic = row["major_topic"] or "Not classified"
    research_type = row["research_type"] or "Not specified"
    abstract = row["abstract"] or "Abstract not available."
    keywords = row["keywords"]
    if keywords:
        keyword_list = [x.strip() for x in re.split(r"[,;|]", keywords) if x.strip()][:8]
    else:
        keyword_list = extract_keywords(f"{row['title']} {row['abstract']}")
    badges = " ".join(f'<span class="badge">{k}</span>' for k in keyword_list)
    st.markdown(f"""
    <div class="paper-card">
        <div class="paper-title">{rank}. {title}</div>
        <div class="small-muted">{journal} • {year} • PMID: {pmid}</div><br>
        <b>Similarity:</b> {row["similarity"]:.3f}
        &nbsp;&nbsp;&nbsp; <b>Topic:</b> {topic}
        &nbsp;&nbsp;&nbsp; <b>Research Type:</b> {research_type}<br><br>
        <b>Keywords:</b><br>{badges}
    </div>
    """, unsafe_allow_html=True)
    with st.expander("Abstract & details"):
        st.write(abstract)
        if row["doi"]:
            st.write(f"DOI: {row['doi']}")

@st.cache_data
def trend_data():
    data = df.copy()
    data["year"] = pd.to_numeric(data["month_year"].str.extract(r"(\d{4})")[0], errors="coerce")
    data = data.dropna(subset=["year"])
    return data.groupby("year").size().sort_index().rename("Papers").to_frame()

with st.sidebar:
    st.markdown("<h2 style='color:white;'>Research Paper<br>Recommendation System</h2>", unsafe_allow_html=True)
    st.write("Intelligent biomedical research discovery, recommendation and analysis.")
    st.markdown("### Navigate")
    page = st.radio("Navigate", ["Search", "Research Trends", "About"], label_visibility="collapsed")
    st.divider()
    st.write(f"Dataset: **{len(df):,} processed papers**")
    st.write("TF-IDF • Cosine Similarity")
    st.info("The current UI uses the processed CSV directly. The SVM classifier can be connected once the final trained model and label mapping are available.")

if page == "Search":
    st.markdown("""
    <div class="hero">
        <h1>🔬 Research Paper Recommendation System</h1>
        <p>Search biomedical literature and find papers related to your research topic.</p>
    </div>
    """, unsafe_allow_html=True)
    col1, col2 = st.columns([4, 1])
    with col1:
        query = st.text_input("Research topic", placeholder="Example: brain tumor detection using MRI", label_visibility="collapsed")
    with col2:
        top_k = st.selectbox("Results", [3, 5, 10], index=1)
    topics = sorted(t for t in df["major_topic"].unique() if t.strip())
    topic_filter = st.selectbox("Research topic filter", ["All"] + topics)
    search_clicked = st.button("🔍 Search Papers", type="primary", use_container_width=True)
    if search_clicked:
        st.session_state["results"] = search_papers(query, top_k, topic_filter)
    results = st.session_state.get("results", pd.DataFrame())
    if not results.empty:
        metric1, metric2, metric3 = st.columns(3)
        with metric1: st.metric("Results", len(results))
        with metric2: st.metric("Top Similarity", f"{results['similarity'].max():.3f}")
        with metric3: st.metric("Top Topic", results.iloc[0]["major_topic"] or "Not classified")
        st.markdown("## 📄 Recommended Papers")
        for rank, (_, row) in enumerate(results.iterrows(), 1):
            show_paper(rank, row)
    elif search_clicked:
        st.warning("No matching papers were found. Try a broader research topic.")
    else:
        st.info("Enter a biomedical research topic above and click Search Papers.")

elif page == "Research Trends":
    st.title("📈 Research Trends")
    yearly = trend_data()
    if yearly.empty:
        st.warning("Publication year information is not available.")
    else:
        st.subheader("Papers by Year")
        st.line_chart(yearly)
    st.subheader("Papers by Biomedical Topic")
    topic_counts = df["major_topic"].replace("", "Unknown").value_counts().head(15)
    st.bar_chart(topic_counts)
    st.subheader("Research Type Distribution")
    type_counts = df["research_type"].replace("", "Unknown").value_counts().head(10)
    st.bar_chart(type_counts)

else:
    st.title("ℹ️ About the Project")
    st.markdown("""
    <div class="about-text">
    <h2>Research Paper Recommendation System</h2>
    <p>This project is designed to help students and researchers find relevant biomedical research papers more easily.</p>
    <h3>Main Techniques</h3>
    <ul>
        <li>Text preprocessing</li>
        <li>TF-IDF vectorization</li>
        <li>Cosine similarity</li>
        <li>Information retrieval</li>
        <li>Paper ranking</li>
        <li>Keyword extraction</li>
    </ul>
    <h3>How the Search Works</h3>
    <ol>
        <li>The user enters a research topic.</li>
        <li>The query is cleaned and converted into a TF-IDF vector.</li>
        <li>Cosine similarity is calculated between the query and the research papers.</li>
        <li>Papers are ranked according to their similarity score.</li>
        <li>The most relevant papers are displayed to the user.</li>
    </ol>
    <h3>Dataset</h3>
    <p>The application uses the processed biomedical research paper dataset available in <code>processed_dataset.csv</code>.</p>
    <h4> Team Members</h4>
    <ul>Aarav Srivastava</ul>
    <ul>Sachin Suman Singh </ul>
    <ul>Angna Agarwal</ul>
    </div>
    """, unsafe_allow_html=True)
    st.divider()
    col1, col2, col3 = st.columns(3)
    with col1: st.metric("Papers", f"{len(df):,}")
    with col2: st.metric("Topics", df["major_topic"].replace("", np.nan).nunique())
    with col3: st.metric("Journals", df["journal"].replace("", np.nan).nunique())
