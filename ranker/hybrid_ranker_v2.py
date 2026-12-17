import os
import re
import numpy as np
import pandas as pd
import faiss

from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = r"D:\Sem-3\youtube_recommendation"

VIDEO_FILE = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "videos_clean.csv"
)

TREND_FILE = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "video_trend_features.csv"
)

EMBEDDING_FILE = os.path.join(
    BASE_DIR,
    "embeddings",
    "video_embeddings.npy"
)

VIDEO_ID_FILE = os.path.join(
    BASE_DIR,
    "embeddings",
    "video_ids.npy"
)

FAISS_FILE = os.path.join(
    BASE_DIR,
    "retrieval",
    "video_index.faiss"
)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("STEP 6 - IMPROVED HYBRID RECOMMENDATION RANKER")
print("=" * 70)

videos = pd.read_csv(VIDEO_FILE)
trend = pd.read_csv(TREND_FILE)

embeddings = np.load(
    EMBEDDING_FILE
)

video_ids = np.load(
    VIDEO_ID_FILE,
    allow_pickle=True
)

index = faiss.read_index(
    FAISS_FILE
)

print("\nVideos       :", len(videos))
print("Trend rows   :", len(trend))
print("Embeddings   :", embeddings.shape)
print("FAISS vectors:", index.ntotal)


# ============================================================
# MERGE DATA
# ============================================================

videos["Video_ID"] = videos["Video_ID"].astype(str)
trend["Video_ID"] = trend["Video_ID"].astype(str)

df = videos.merge(
    trend,
    on="Video_ID",
    how="left",
    suffixes=("", "_trend")
)

print("Merged rows  :", len(df))


# ============================================================
# NUMERIC CLEANING
# ============================================================

numeric_columns = [
    "Views",
    "Likes",
    "Comments",
    "Engagement_Rate",
    "Log_Views",
    "Video_Age_Days",
    "Trend_Score"
]

for col in numeric_columns:

    if col in df.columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        ).fillna(0)


# ============================================================
# TEXT PREPARATION
# ============================================================

text_columns = [
    "Title",
    "Description",
    "Tags",
    "Channel_Name"
]

for col in text_columns:

    if col in df.columns:

        df[col] = (
            df[col]
            .fillna("")
            .astype(str)
        )

df["Search_Text"] = (
    df["Title"] + " " +
    df["Description"] + " " +
    df["Tags"] + " " +
    df["Channel_Name"]
).str.lower()


# ============================================================
# NORMALIZATION
# ============================================================

def min_max_normalize(series):

    series = pd.to_numeric(
        series,
        errors="coerce"
    ).fillna(0)

    min_value = series.min()
    max_value = series.max()

    if max_value == min_value:

        return pd.Series(
            np.ones(len(series)) * 0.5,
            index=series.index
        )

    return (
        (series - min_value)
        /
        (max_value - min_value)
    )


df["Engagement_Normalized"] = min_max_normalize(
    df["Engagement_Rate"]
)

df["Trend_Normalized"] = min_max_normalize(
    df["Trend_Score"]
)


# ============================================================
# FRESHNESS
# ============================================================

if "Video_Age_Days" in df.columns:

    age = df["Video_Age_Days"].clip(
        lower=0
    )

    max_age = age.max()

    if max_age > 0:

        df["Freshness_Normalized"] = (
            1 - age / max_age
        )

    else:

        df["Freshness_Normalized"] = 0.5

else:

    df["Freshness_Normalized"] = 0.5


# ============================================================
# TOKENIZATION
# ============================================================

def tokenize(text):

    text = str(text).lower()

    return set(
        re.findall(
            r"\b[a-zA-Z0-9]+\b",
            text
        )
    )


# ============================================================
# KEYWORD RELEVANCE
# ============================================================

def keyword_relevance(query, text):

    query_tokens = tokenize(query)
    text_tokens = tokenize(text)

    if not query_tokens or not text_tokens:

        return 0.0

    matched = query_tokens.intersection(
        text_tokens
    )

    return len(matched) / len(query_tokens)


# ============================================================
# SENTENCE TRANSFORMER
# ============================================================

print("\nLoading Sentence Transformer...")

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("Model loaded.")


# ============================================================
# RECOMMENDATION FUNCTION
# ============================================================

def recommend(
    query,
    top_k=10,
    candidate_k=100
):

    print("\n" + "=" * 70)
    print("QUERY:", query)
    print("=" * 70)

    # --------------------------------------------------------
    # QUERY EMBEDDING
    # --------------------------------------------------------

    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    )

    # --------------------------------------------------------
    # FAISS RETRIEVAL
    # --------------------------------------------------------

    similarities, indices = index.search(
        query_embedding,
        candidate_k
    )

    similarities = similarities[0]
    indices = indices[0]

    candidates = []

    # --------------------------------------------------------
    # BUILD CANDIDATES
    # --------------------------------------------------------

    for similarity, idx in zip(
        similarities,
        indices
    ):

        if idx < 0:
            continue

        if idx >= len(video_ids):
            continue

        video_id = str(
            video_ids[idx]
        )

        matching = df[
            df["Video_ID"] == video_id
        ]

        if matching.empty:
            continue

        row = matching.iloc[0]

        keyword_score = keyword_relevance(
            query,
            row["Search_Text"]
        )

        candidates.append({

            "Video_ID": video_id,

            "Title": row["Title"],

            "Channel_Name": row[
                "Channel_Name"
            ],

            "Views": row["Views"],

            "Likes": row["Likes"],

            "Comments": row["Comments"],

            "Engagement_Rate": row[
                "Engagement_Rate"
            ],

            "Semantic_Similarity": float(
                similarity
            ),

            "Keyword_Relevance": keyword_score,

            "Engagement_Normalized": row[
                "Engagement_Normalized"
            ],

            "Trend_Normalized": row[
                "Trend_Normalized"
            ],

            "Freshness_Normalized": row[
                "Freshness_Normalized"
            ]
        })

    results = pd.DataFrame(
        candidates
    )

    if results.empty:

        print("No recommendations found.")

        return results

    # --------------------------------------------------------
    # NORMALIZE SEMANTIC SCORE
    # --------------------------------------------------------

    results[
        "Semantic_Normalized"
    ] = min_max_normalize(
        results["Semantic_Similarity"]
    )

    # --------------------------------------------------------
    # HYBRID V2 SCORE
    # --------------------------------------------------------

    results["Hybrid_Score"] = (

        0.40 *
        results["Semantic_Normalized"]

        +

        0.25 *
        results["Keyword_Relevance"]

        +

        0.15 *
        results["Engagement_Normalized"]

        +

        0.10 *
        results["Trend_Normalized"]

        +

        0.10 *
        results["Freshness_Normalized"]

    )

    # --------------------------------------------------------
    # SORT
    # --------------------------------------------------------

    results = results.sort_values(
        "Hybrid_Score",
        ascending=False
    )

    results = results.head(
        top_k
    )

    results["Rank"] = range(
        1,
        len(results) + 1
    )

    # --------------------------------------------------------
    # OUTPUT COLUMNS
    # --------------------------------------------------------

    results = results[
        [
            "Rank",
            "Video_ID",
            "Title",
            "Channel_Name",
            "Semantic_Similarity",
            "Keyword_Relevance",
            "Engagement_Rate",
            "Trend_Normalized",
            "Freshness_Normalized",
            "Hybrid_Score"
        ]
    ]

    return results


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    query = input(
        "\nEnter your recommendation query: "
    )

    results = recommend(
        query=query,
        top_k=10,
        candidate_k=100
    )

    print("\n")
    print("=" * 70)
    print("TOP RECOMMENDATIONS")
    print("=" * 70)

    if not results.empty:

        for _, row in results.iterrows():

            print(
                f"\n#{int(row['Rank'])} "
                f"{row['Title']}"
            )

            print(
                f"Channel : "
                f"{row['Channel_Name']}"
            )

            print(
                f"Semantic Similarity : "
                f"{row['Semantic_Similarity']:.4f}"
            )

            print(
                f"Keyword Relevance   : "
                f"{row['Keyword_Relevance']:.4f}"
            )

            print(
                f"Engagement Rate     : "
                f"{row['Engagement_Rate']:.4f}"
            )

            print(
                f"Trend Score         : "
                f"{row['Trend_Normalized']:.4f}"
            )

            print(
                f"Hybrid Score        : "
                f"{row['Hybrid_Score']:.4f}"
            )

    print("\n" + "=" * 70)
    print("RECOMMENDATION COMPLETE")
    print("=" * 70)