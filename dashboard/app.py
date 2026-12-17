
import os
import re
import sys
import numpy as np
import pandas as pd
import streamlit as st
import faiss
import torch
import joblib

from pathlib import Path
from sentence_transformers import SentenceTransformer


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

VIDEO_FILE = BASE_DIR / "data" / "processed" / "videos_clean.csv"
TREND_FILE = BASE_DIR / "data" / "processed" / "video_trend_features.csv"
EMBEDDING_FILE = BASE_DIR / "embeddings" / "video_embeddings.npy"
VIDEO_ID_FILE = BASE_DIR / "embeddings" / "video_ids.npy"
FAISS_FILE = BASE_DIR / "retrieval" / "video_index.faiss"

RANKER_MODEL = BASE_DIR / "ranker" / "models" / "dnn_ranker.pt"
RANKER_SCALER = BASE_DIR / "ranker" / "models" / "ranker_scaler.joblib"
RANKER_DATA = BASE_DIR / "ranker" / "ranker_training_data.csv"

EVALUATION_FILE = BASE_DIR / "evaluation" / "evaluation_results.csv"


# ============================================================
# PAGE
# ============================================================

st.set_page_config(
    page_title="YouTube Recommendation System",
    page_icon="▶️",
    layout="wide",
)


# ============================================================
# HELPERS
# ============================================================

def min_max_normalize(series):
    series = pd.to_numeric(series, errors="coerce").fillna(0)

    if len(series) == 0:
        return series

    mn = series.min()
    mx = series.max()

    if mx == mn:
        return pd.Series(
            np.ones(len(series)) * 0.5,
            index=series.index,
        )

    return (series - mn) / (mx - mn)


def tokenize(text):
    return set(
        re.findall(
            r"\b[a-zA-Z0-9]+\b",
            str(text).lower(),
        )
    )


def keyword_relevance(query, text):
    q = tokenize(query)
    t = tokenize(text)

    if not q:
        return 0.0

    return len(q.intersection(t)) / len(q)


# ============================================================
# DNN RANKER
# ============================================================

class DNNRanker(torch.nn.Module):
    def __init__(self, input_features):
        super().__init__()

        self.network = torch.nn.Sequential(
            torch.nn.Linear(input_features, 64),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(64, 32),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(32, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, 1),
            torch.nn.Sigmoid(),
        )

    def forward(self, x):
        return self.network(x)


# ============================================================
# LOAD SYSTEM
# ============================================================

@st.cache_resource
def load_system():

    videos = pd.read_csv(VIDEO_FILE)
    trend = pd.read_csv(TREND_FILE)

    embeddings = np.load(EMBEDDING_FILE)
    video_ids = np.load(VIDEO_ID_FILE, allow_pickle=True)

    index = faiss.read_index(str(FAISS_FILE))

    videos["Video_ID"] = videos["Video_ID"].astype(str)
    trend["Video_ID"] = trend["Video_ID"].astype(str)

    df = videos.merge(
        trend,
        on="Video_ID",
        how="left",
        suffixes=("", "_trend"),
    )

    numeric_columns = [
        "Views",
        "Likes",
        "Comments",
        "Engagement_Rate",
        "Log_Views",
        "Video_Age_Days",
        "Trend_Score",
    ]

    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col],
                errors="coerce",
            ).fillna(0)

    text_columns = [
        "Title",
        "Description",
        "Tags",
        "Channel_Name",
    ]

    for col in text_columns:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)

    df["Search_Text"] = (
        df["Title"]
        + " "
        + df["Description"]
        + " "
        + df["Tags"]
        + " "
        + df["Channel_Name"]
    ).str.lower()

    df["Engagement_Normalized"] = min_max_normalize(
        df["Engagement_Rate"]
    )

    df["Trend_Normalized"] = min_max_normalize(
        df["Trend_Score"]
    )

    age = pd.to_numeric(
        df.get("Video_Age_Days", 0),
        errors="coerce",
    ).fillna(0).clip(lower=0)

    max_age = age.max()

    if max_age > 0:
        df["Freshness_Normalized"] = 1 - age / max_age
    else:
        df["Freshness_Normalized"] = 0.5

    # Make sure all columns expected by the ranker exist.
    if RANKER_DATA.exists():
        training = pd.read_csv(RANKER_DATA)

        feature_columns = [
            c for c in training.columns
            if c != "Ranking_Target"
            and pd.api.types.is_numeric_dtype(training[c])
        ]

        # Keep only the model's feature count.
        feature_columns = feature_columns[:26]
    else:
        feature_columns = []

    scaler = None
    model = None

    if RANKER_SCALER.exists() and RANKER_MODEL.exists():
        scaler = joblib.load(RANKER_SCALER)

        input_features = getattr(
            scaler,
            "n_features_in_",
            len(feature_columns) if feature_columns else 26,
        )

        model = DNNRanker(input_features)

        checkpoint = torch.load(
            RANKER_MODEL,
            map_location="cpu",
        )

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            checkpoint = checkpoint["model_state_dict"]

        model.load_state_dict(checkpoint)
        model.eval()

    transformer = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    return (
        df,
        embeddings,
        video_ids,
        index,
        transformer,
        model,
        scaler,
        feature_columns,
    )


# ============================================================
# RECOMMENDATION
# ============================================================

def recommend(
    query,
    df,
    index,
    video_ids,
    transformer,
    dnn_model,
    scaler,
    feature_columns,
    top_k=10,
    candidate_k=100,
):

    query_embedding = transformer.encode(
        [query],
        normalize_embeddings=True,
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32",
    )

    similarities, indices = index.search(
        query_embedding,
        candidate_k,
    )

    candidates = []

    for similarity, idx in zip(
        similarities[0],
        indices[0],
    ):

        if idx < 0 or idx >= len(video_ids):
            continue

        video_id = str(video_ids[idx])

        matching = df[
            df["Video_ID"] == video_id
        ]

        if matching.empty:
            continue

        row = matching.iloc[0]

        keyword_score = keyword_relevance(
            query,
            row["Search_Text"],
        )

        candidates.append({
            "Video_ID": video_id,
            "Title": row["Title"],
            "Channel_Name": row["Channel_Name"],
            "Views": row["Views"],
            "Likes": row["Likes"],
            "Comments": row["Comments"],
            "Engagement_Rate": row["Engagement_Rate"],
            "Semantic_Similarity": float(similarity),
            "Keyword_Relevance": keyword_score,
            "Engagement_Normalized": row["Engagement_Normalized"],
            "Trend_Normalized": row["Trend_Normalized"],
            "Freshness_Normalized": row["Freshness_Normalized"],
        })

    results = pd.DataFrame(candidates)

    if results.empty:
        return results

    results["Semantic_Normalized"] = min_max_normalize(
        results["Semantic_Similarity"]
    )

    # Hybrid V2
    results["Hybrid_Score"] = (
        0.40 * results["Semantic_Normalized"]
        + 0.25 * results["Keyword_Relevance"]
        + 0.15 * results["Engagement_Normalized"]
        + 0.10 * results["Trend_Normalized"]
        + 0.10 * results["Freshness_Normalized"]
    )

    # --------------------------------------------------------
    # DNN RERANKING
    # --------------------------------------------------------

    results["DNN_Score"] = results["Hybrid_Score"]

    if (
        dnn_model is not None
        and scaler is not None
        and feature_columns
    ):

        # Use the ranker's actual training feature names
        # where they are available.
        feature_frame = pd.DataFrame(index=results.index)

        for col in feature_columns:

            if col in results.columns:
                feature_frame[col] = results[col]

            elif col == "Semantic_Similarity":
                feature_frame[col] = results["Semantic_Similarity"]

            elif col == "Keyword_Relevance":
                feature_frame[col] = results["Keyword_Relevance"]

            elif col == "Engagement_Normalized":
                feature_frame[col] = results["Engagement_Normalized"]

            elif col == "Trend_Normalized":
                feature_frame[col] = results["Trend_Normalized"]

            elif col == "Freshness_Normalized":
                feature_frame[col] = results["Freshness_Normalized"]

            elif col == "Hybrid_Score":
                feature_frame[col] = results["Hybrid_Score"]

            else:
                feature_frame[col] = 0.0

        try:
            X = scaler.transform(feature_frame)

            with torch.no_grad():
                predictions = dnn_model(
                    torch.tensor(
                        X,
                        dtype=torch.float32,
                    )
                ).numpy().reshape(-1)

            results["DNN_Score"] = predictions

        except Exception:
            # The dashboard remains usable even if the
            # saved ranker expects a feature layout that differs
            # from the current candidate frame.
            results["DNN_Score"] = results["Hybrid_Score"]

    # Final score: combine retrieval/hybrid and DNN.
    results["Final_Score"] = (
        0.40 * results["Hybrid_Score"]
        + 0.60 * results["DNN_Score"]
    )

    results = (
        results
        .sort_values(
            "Final_Score",
            ascending=False,
        )
        .head(top_k)
        .copy()
    )

    results["Rank"] = range(
        1,
        len(results) + 1,
    )

    return results


# ============================================================
# EXPLANATION
# ============================================================

def generate_explanation(row):

    reasons = []

    if row["Keyword_Relevance"] >= 0.5:
        reasons.append("Query keywords matched")

    if row["Semantic_Similarity"] >= 0.40:
        reasons.append("Strong semantic similarity")

    if row["Trend_Normalized"] >= 0.60:
        reasons.append("Strong trend signal")

    if row["Engagement_Normalized"] >= 0.60:
        reasons.append("Strong engagement signal")

    if row["Freshness_Normalized"] >= 0.60:
        reasons.append("Fresh content")

    if not reasons:
        reasons.append("Relevant according to the ranking model")

    return reasons


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("Recommendation Settings")

top_k = st.sidebar.slider(
    "Number of recommendations",
    min_value=5,
    max_value=20,
    value=10,
)

candidate_k = st.sidebar.slider(
    "FAISS candidate count",
    min_value=20,
    max_value=200,
    value=100,
    step=10,
)

st.sidebar.markdown("---")

st.sidebar.write(
    "Pipeline: FAISS → Hybrid V2 → DNN → Explainability"
)


# ============================================================
# HEADER
# ============================================================

st.title("▶️ YouTube Recommendation System")

st.markdown(
    """
**Semantic Retrieval + Hybrid Ranking + DNN Reranking + Explainability**
"""
)

query = st.text_input(
    "Enter your recommendation query",
    placeholder="e.g. movie trailer, technology news, cricket",
)

search_clicked = st.button(
    "🔍 Get Recommendations",
    type="primary",
)


# ============================================================
# LOAD
# ============================================================

try:

    (
        df,
        embeddings,
        video_ids,
        index,
        transformer,
        dnn_model,
        scaler,
        feature_columns,
    ) = load_system()

except Exception as exc:

    st.error(
        "Could not load the recommendation system."
    )

    st.exception(exc)

    st.stop()


# ============================================================
# SYSTEM STATUS
# ============================================================

with st.expander("System Status"):

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Videos",
        len(df),
    )

    c2.metric(
        "Embeddings",
        f"{embeddings.shape[0]} × {embeddings.shape[1]}",
    )

    c3.metric(
        "FAISS Vectors",
        index.ntotal,
    )

    c4.metric(
        "DNN Ranker",
        "Loaded" if dnn_model is not None else "Fallback",
    )


# ============================================================
# RESULTS
# ============================================================

if search_clicked and query.strip():

    with st.spinner("Generating recommendations..."):

        results = recommend(
            query=query.strip(),
            df=df,
            index=index,
            video_ids=video_ids,
            transformer=transformer,
            dnn_model=dnn_model,
            scaler=scaler,
            feature_columns=feature_columns,
            top_k=top_k,
            candidate_k=candidate_k,
        )

    if results.empty:

        st.warning(
            "No recommendations found."
        )

    else:

        st.subheader(
            f"Recommendations for: **{query.strip()}**"
        )

        for _, row in results.iterrows():

            st.markdown("---")

            left, right = st.columns(
                [4, 1]
            )

            with left:

                st.markdown(
                    f"### #{int(row['Rank'])}  {row['Title']}"
                )

                st.write(
                    f"**Channel:** {row['Channel_Name']}"
                )

                explanations = generate_explanation(
                    row
                )

                st.write(
                    "**Why recommended:** "
                    + " • ".join(
                        explanations
                    )
                )

            with right:

                st.metric(
                    "Final Score",
                    f"{row['Final_Score']:.4f}",
                )

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Semantic",
                f"{row['Semantic_Similarity']:.4f}",
            )

            c2.metric(
                "Keyword",
                f"{row['Keyword_Relevance']:.4f}",
            )

            c3.metric(
                "Trend",
                f"{row['Trend_Normalized']:.4f}",
            )

            c4.metric(
                "DNN",
                f"{row['DNN_Score']:.4f}",
            )

        # ----------------------------------------------------
        # SCORE BREAKDOWN
        # ----------------------------------------------------

        st.markdown("---")
        st.subheader("Score Breakdown")

        selected = results.copy()

        chart_data = selected[
            [
                "Semantic_Similarity",
                "Keyword_Relevance",
                "Engagement_Normalized",
                "Trend_Normalized",
                "Freshness_Normalized",
                "DNN_Score",
            ]
        ].copy()

        chart_data.index = [
            f"#{int(r)}"
            for r in selected["Rank"]
        ]

        st.bar_chart(chart_data)


# ============================================================
# EVALUATION
# ============================================================

st.markdown("---")
st.subheader("Model Evaluation")

if EVALUATION_FILE.exists():

    evaluation = pd.read_csv(
        EVALUATION_FILE
    )

    if not evaluation.empty:

        average = (
            evaluation
            .groupby("Method")[
                [
                    "Precision@10",
                    "Recall@10",
                    "NDCG@10",
                    "MRR@10",
                ]
            ]
            .mean()
            .sort_values(
                "NDCG@10",
                ascending=False,
            )
        )

        st.dataframe(
            average,
            use_container_width=True,
        )

        st.bar_chart(
            average[
                [
                    "Precision@10",
                    "NDCG@10",
                ]
            ]
        )

else:

    st.info(
        "Evaluation results file was not found."
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "YouTube Recommendation System | "
    "FAISS Retrieval • Hybrid Ranking • DNN Reranking • Explainability"
)
