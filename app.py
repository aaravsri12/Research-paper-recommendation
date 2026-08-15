
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import MiniBatchKMeans

# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------
st.set_page_config(
    page_title="BioPaper AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "processed_dataset.csv"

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
# DATA
# ------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    for c in ["title", "abstract", "keywords", "major_topic", "journal",
              "research_type", "doi", "month_year", "pmid", "processed_text"]:
        if c not in df.columns:
            df[c] = ""
        df[c] = df[c].fillna("").astype(str)
    return df

@st.cache_resource
def build_search_index(texts):
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=5000,
        ngram_range=(1, 2),
        min_df=2,
    )
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix

df = load_data()
vectorizer, tfidf_matrix = build_search_index(df["processed_text"].tolist())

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
    return result

def extract_keywords(text, n=8):
    if not text:
        return []
    vec = TfidfVectorizer(
        stop_words="english",
        max_features=1000,
        ngram_range=(1, 2),
    )
    try:
        x = vec.fit_transform([text])
        vals = x.toarray()[0]
        terms = np.array(vec.get_feature_names_out())
        order = vals.argsort()[::-1]
        return terms[order[:n]].tolist()
    except Exception:
        return []

def specificity_scores(indices):
    # Average IDF of terms present in each paper: a simple vocabulary
    # specificity proxy for ordering papers into a learning roadmap.
    row_nnz = tfidf_matrix[indices].getnnz(axis=1)
    scores = np.asarray(tfidf_matrix[indices].sum(axis=1)).ravel()
    return scores / np.maximum(row_nnz, 1)

def make_roadmap(results):
    if results.empty:
        return {}

    indices = results.index.tolist()
    scores = specificity_scores(indices)
    order = np.argsort(scores)

    n = len(order)
    levels = {}
    for rank, pos in enumerate(order):
        if rank < max(1, int(np.ceil(n / 3))):
            level = "Beginner"
        elif rank < max(2, int(np.ceil(2 * n / 3))):
            level = "Intermediate"
        else:
            level = "Advanced"
        row = results.iloc[pos]
        levels.setdefault(level, []).append({
            "title": row["title"],
            "pmid": row["pmid"],
            "score": float(scores[pos]),
        })
    return levels

@st.cache_data
def trend_data():
    x = df.copy()
    x["year"] = pd.to_numeric(
        x["month_year"].str.extract(r"(\d{4})")[0], errors="coerce"
    )
    return x

@st.cache_data
def gap_analysis(n_clusters=8):
    texts = df["processed_text"].fillna("")
    sample = min(len(df), 5000)
    work_df = df.sample(sample, random_state=42) if len(df) > sample else df
    x = vectorizer.transform(work_df["processed_text"])
    model = MiniBatchKMeans(
        n_clusters=min(n_clusters, len(work_df)),
        random_state=42,
        n_init=5,
        batch_size=256,
    )
    labels = model.fit_predict(x)
    tmp = work_df.copy()
    tmp["cluster"] = labels
    rows = []
    for cluster, group in tmp.groupby("cluster"):
        terms = model.cluster_centers_[cluster]
        top_idx = np.argsort(terms)[-8:][::-1]
        top_terms = [vectorizer.get_feature_names_out()[i] for i in top_idx]
        size = len(group)
        rows.append({
            "Cluster": int(cluster),
            "Papers": size,
            "Gap Score": round(1 - size / len(tmp), 4),
            "Dominant Topic": group["major_topic"].replace("Unknown", np.nan).mode().iloc[0]
                if not group["major_topic"].replace("Unknown", np.nan).dropna().empty
                else "Unknown",
            "Top Terms": ", ".join(top_terms),
        })
    return pd.DataFrame(rows).sort_values("Gap Score", ascending=False)

# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🔬 BioPaper AI")
    st.caption("Biomedical Research Paper Recommendation System")
    page = st.radio(
        "Navigate",
        ["Search", "Learning Roadmap", "Research Gaps", "Research Trends", "About"],
        index=0,
    )
    st.divider()
    st.caption(f"Dataset: {len(df):,} processed papers")
    st.caption("TF-IDF • Cosine Similarity • K-Means")
    st.info(
        "The current UI uses the processed CSV directly. "
        "SVM classification can be plugged in once the final trained "
        "classifier and label mapping are available."
    )

# ------------------------------------------------------------
# HERO
# ------------------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>🔬 BioPaper AI</h1>
    <p>Intelligent biomedical research discovery, recommendation and analysis.</p>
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
            "Top Topic",
            results.iloc[0]["major_topic"] if results.iloc[0]["major_topic"] != "Unknown"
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
            a.metric("Similarity", f"{row['similarity']:.3f}")
            b.metric("Topic", row["major_topic"] or "Unknown")
            c.metric("Research Type", row["research_type"] or "Unknown")

            with st.expander("Abstract & details"):
                st.write(row["abstract"])
                kws = row["keywords"]
                if not kws or kws == "nan":
                    kws_list = extract_keywords(row["processed_text"])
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

        st.markdown("### 📚 Suggested Learning Roadmap")
        roadmap = make_roadmap(results)
        for level in ["Beginner", "Intermediate", "Advanced"]:
            with st.expander(level, expanded=(level == "Beginner")):
                items = roadmap.get(level, [])
                if not items:
                    st.caption("No papers in this level.")
                for i, item in enumerate(items, 1):
                    st.write(f"**{i}. {item['title']}**")
                    st.caption(
                        f"PMID: {item['pmid']} • specificity score: {item['score']:.4f}"
                    )

# ============================================================
# ROADMAP
# ============================================================
elif page == "Learning Roadmap":
    st.markdown("### 📚 Learning Roadmap")
    results = st.session_state.get("results", pd.DataFrame())

    if results.empty:
        st.info("Search for papers first. Your recommended papers will appear here.")
    else:
        st.write(f"Roadmap generated for: **{st.session_state.get('query', '')}**")
        roadmap = make_roadmap(results)
        cols = st.columns(3)
        for col, level in zip(cols, ["Beginner", "Intermediate", "Advanced"]):
            with col:
                st.markdown(f"#### {level}")
                for i, item in enumerate(roadmap.get(level, []), 1):
                    st.markdown(
                        f'<div class="card"><b>{i}. {item["title"]}</b>'
                        f'<br><span class="muted">PMID: {item["pmid"]}</span></div>',
                        unsafe_allow_html=True,
                    )

# ============================================================
# GAPS
# ============================================================
elif page == "Research Gaps":
    st.markdown("### 🔎 Potential Research Gaps")
    st.caption(
        "Potential gaps are inferred from relatively small K-Means clusters. "
        "They are not expert-validated research gaps."
    )
    k = st.slider("Number of clusters", 4, 12, 8)
    if st.button("Run Gap Analysis", type="primary"):
        with st.spinner("Clustering research topics..."):
            st.session_state["gaps"] = gap_analysis(k)

    gaps = st.session_state.get("gaps")
    if gaps is not None:
        st.dataframe(gaps, use_container_width=True, hide_index=True)
        st.bar_chart(gaps.set_index("Cluster")["Gap Score"].head(10))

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
        "built around Information Retrieval and Machine Learning concepts."
    )

    a, b, c = st.columns(3)
    a.metric("Processed Papers", f"{len(df):,}")
    b.metric("TF-IDF Features", "5,000 max")
    c.metric("Search Method", "Cosine Similarity")

    st.markdown("""
    **Current implemented UI modules**

    - Research paper search and ranking
    - TF-IDF representation
    - Cosine-similarity recommendation
    - Paper metadata and abstracts
    - Keyword display/extraction
    - Learning roadmap
    - Potential research-gap analysis
    - Research trend visualization

    **Next integration:** connect the trained SVM classifier from your
    existing repository so each recommended paper can display its predicted
    biomedical category and confidence.
    """)
