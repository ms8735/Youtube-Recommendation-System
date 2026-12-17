
import os
import re
import warnings

import numpy as np
import pandas as pd
import faiss

from sentence_transformers import SentenceTransformer
import torch


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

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

RANKER_DATA_FILE = os.path.join(
    BASE_DIR,
    "ranker",
    "ranker_training_data.csv"
)


# ============================================================
# PRINT HEADER
# ============================================================

print("=" * 70)
print("STEP 9 - EXPLAINABLE DNN RECOMMENDATION SYSTEM")
print("=" * 70)


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading data...")

videos = pd.read_csv(
    VIDEO_FILE
)

trend = pd.read_csv(
    TREND_FILE
)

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

print("Videos       :", len(videos))
print("Trend rows   :", len(trend))
print("Embeddings   :", embeddings.shape)
print("FAISS vectors:", index.ntotal)


# ============================================================
# NORMALIZE VIDEO IDS
# ============================================================

videos["Video_ID"] = (
    videos["Video_ID"]
    .astype(str)
    .str.strip()
)

trend["Video_ID"] = (
    trend["Video_ID"]
    .astype(str)
    .str.strip()
)

video_ids = np.asarray(
    video_ids
).astype(str)


# ============================================================
# MERGE VIDEO + TREND DATA
# ============================================================

print("\nMerging video and trend data...")

df = videos.merge(
    trend,
    on="Video_ID",
    how="left",
    suffixes=("", "_trend")
)

print("Merged rows :", len(df))


# ============================================================
# REMOVE DUPLICATE COLUMNS
# ============================================================

# Sometimes a previous pipeline creates columns such as
# Trend_Score_trend. Prefer the original Trend_Score if it
# exists and otherwise use the trend version.

if (
    "Trend_Score" not in df.columns
    and
    "Trend_Score_trend" in df.columns
):

    df["Trend_Score"] = df[
        "Trend_Score_trend"
    ]


if (
    "Video_Age_Days" not in df.columns
    and
    "Video_Age_Days_trend" in df.columns
):

    df["Video_Age_Days"] = df[
        "Video_Age_Days_trend"
    ]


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
# REQUIRED BASE FEATURES
# ============================================================

print("\nChecking base features...")


# ------------------------------------------------------------
# Engagement Rate
# ------------------------------------------------------------

if "Engagement_Rate" not in df.columns:

    # Try to calculate it from Likes, Comments and Views.

    if (
        "Views" in df.columns
        and
        "Likes" in df.columns
        and
        "Comments" in df.columns
    ):

        views = pd.to_numeric(
            df["Views"],
            errors="coerce"
        ).fillna(0)

        likes = pd.to_numeric(
            df["Likes"],
            errors="coerce"
        ).fillna(0)

        comments = pd.to_numeric(
            df["Comments"],
            errors="coerce"
        ).fillna(0)

        df["Engagement_Rate"] = np.where(
            views > 0,
            (likes + comments) / views,
            0.0
        )

    else:

        raise ValueError(
            "Engagement_Rate is missing and "
            "Views/Likes/Comments are unavailable."
        )


df["Engagement_Rate"] = pd.to_numeric(
    df["Engagement_Rate"],
    errors="coerce"
).fillna(0)


# ------------------------------------------------------------
# Trend Score
# ------------------------------------------------------------

if "Trend_Score" not in df.columns:

    print(
        "Warning: Trend_Score not found. "
        "Using 0."
    )

    df["Trend_Score"] = 0.0


df["Trend_Score"] = pd.to_numeric(
    df["Trend_Score"],
    errors="coerce"
).fillna(0)


# ------------------------------------------------------------
# Video Age
# ------------------------------------------------------------

if "Video_Age_Days" not in df.columns:

    print(
        "Warning: Video_Age_Days not found. "
        "Using neutral freshness."
    )

    df["Video_Age_Days"] = 0.0


df["Video_Age_Days"] = pd.to_numeric(
    df["Video_Age_Days"],
    errors="coerce"
).fillna(0)

df["Video_Age_Days"] = (
    df["Video_Age_Days"]
    .clip(lower=0)
)


# ============================================================
# NORMALIZATION FUNCTION
# ============================================================

def normalize_column(series):

    series = pd.to_numeric(
        series,
        errors="coerce"
    ).fillna(0)

    min_value = series.min()
    max_value = series.max()

    if (
        pd.isna(min_value)
        or
        pd.isna(max_value)
        or
        max_value == min_value
    ):

        return pd.Series(
            0.5,
            index=series.index,
            dtype=float
        )

    return (
        (series - min_value)
        /
        (max_value - min_value)
    ).clip(
        0.0,
        1.0
    )


# ============================================================
# CREATE RANKING FEATURES
# ============================================================

print("\nCreating ranking features...")


# ------------------------------------------------------------
# ENGAGEMENT NORMALIZED
# ------------------------------------------------------------

df["Engagement_Normalized"] = (
    normalize_column(
        df["Engagement_Rate"]
    )
)


# ------------------------------------------------------------
# TREND NORMALIZED
# ------------------------------------------------------------

df["Trend_Normalized"] = (
    normalize_column(
        df["Trend_Score"]
    )
)


# ------------------------------------------------------------
# FRESHNESS NORMALIZED
# ------------------------------------------------------------

max_age = df[
    "Video_Age_Days"
].max()

if (
    pd.isna(max_age)
    or
    max_age <= 0
):

    df["Freshness_Normalized"] = 0.5

else:

    df["Freshness_Normalized"] = (
        1.0
        -
        (
            df["Video_Age_Days"]
            /
            max_age
        )
    ).clip(
        0.0,
        1.0
    )


# ============================================================
# FINAL FEATURE VERIFICATION
# ============================================================

print("\nAvailable columns:")
print(df.columns.tolist())


required_columns = [
    "Engagement_Normalized",
    "Trend_Normalized",
    "Freshness_Normalized"
]

for col in required_columns:

    if col not in df.columns:

        raise ValueError(
            f"Required column missing: {col}"
        )


print(
    "\nRanking features verified successfully."
)


print(
    "\nRanking feature preview:"
)

print(
    df[
        [
            "Engagement_Normalized",
            "Trend_Normalized",
            "Freshness_Normalized"
        ]
    ].head()
)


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

    else:

        df[col] = ""


df["Search_Text"] = (
    df["Title"]
    + " "
    + df["Description"]
    + " "
    + df["Tags"]
    + " "
    + df["Channel_Name"]
).str.lower()


# ============================================================
# TOKENIZATION
# ============================================================

def tokenize(text):

    text = str(
        text
    ).lower()

    return set(
        re.findall(
            r"\b[a-zA-Z0-9]+\b",
            text
        )
    )


# ============================================================
# KEYWORD RELEVANCE
# ============================================================

def keyword_relevance(
    query,
    text
):

    query_tokens = tokenize(
        query
    )

    text_tokens = tokenize(
        text
    )

    if (
        not query_tokens
        or
        not text_tokens
    ):

        return 0.0

    matched = (
        query_tokens
        .intersection(
            text_tokens
        )
    )

    return (
        len(matched)
        /
        len(query_tokens)
    )


# ============================================================
# LOAD SENTENCE TRANSFORMER
# ============================================================

print(
    "\nLoading SentenceTransformer..."
)

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("Model loaded.")


# ============================================================
# SEMANTIC SIMILARITY
# ============================================================

def semantic_similarity(
    query_embedding,
    video_embedding
):

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    )

    video_embedding = np.asarray(
        video_embedding,
        dtype="float32"
    )

    query_norm = np.linalg.norm(
        query_embedding
    )

    video_norm = np.linalg.norm(
        video_embedding
    )

    if (
        query_norm == 0
        or
        video_norm == 0
    ):

        return 0.0

    return float(
        np.dot(
            query_embedding,
            video_embedding
        )
        /
        (
            query_norm
            *
            video_norm
        )
    )


# ============================================================
# MIN-MAX NORMALIZATION
# ============================================================

def min_max_normalize(
    series
):

    series = pd.to_numeric(
        series,
        errors="coerce"
    ).fillna(0)

    minimum = series.min()
    maximum = series.max()

    if (
        pd.isna(minimum)
        or
        pd.isna(maximum)
        or
        maximum == minimum
    ):

        return pd.Series(
            0.5,
            index=series.index
        )

    return (
        (series - minimum)
        /
        (maximum - minimum)
    ).clip(
        0.0,
        1.0
    )


# ============================================================
# EXPLANATION GENERATOR
# ============================================================

def generate_explanation(
    row,
    query
):

    reasons = []

    # --------------------------------------------------------
    # Semantic relevance
    # --------------------------------------------------------

    semantic_score = float(
        row.get(
            "Semantic_Similarity",
            0.0
        )
    )

    keyword_score = float(
        row.get(
            "Keyword_Relevance",
            0.0
        )
    )

    engagement_score = float(
        row.get(
            "Engagement_Normalized",
            0.0
        )
    )

    trend_score = float(
        row.get(
            "Trend_Normalized",
            0.0
        )
    )

    freshness_score = float(
        row.get(
            "Freshness_Normalized",
            0.0
        )
    )

    # --------------------------------------------------------
    # Query relevance
    # --------------------------------------------------------

    if semantic_score >= 0.50:

        reasons.append(
            "strong semantic similarity to your query"
        )

    elif semantic_score >= 0.35:

        reasons.append(
            "good semantic similarity to your query"
        )

    elif semantic_score >= 0.20:

        reasons.append(
            "some semantic relevance to your query"
        )


    # --------------------------------------------------------
    # Keyword relevance
    # --------------------------------------------------------

    if keyword_score >= 0.80:

        reasons.append(
            "the query keywords closely match the video content"
        )

    elif keyword_score >= 0.50:

        reasons.append(
            "several query keywords match the video content"
        )


    # --------------------------------------------------------
    # Engagement
    # --------------------------------------------------------

    if engagement_score >= 0.70:

        reasons.append(
            "high relative audience engagement"
        )

    elif engagement_score >= 0.40:

        reasons.append(
            "moderate audience engagement"
        )


    # --------------------------------------------------------
    # Trend
    # --------------------------------------------------------

    if trend_score >= 0.70:

        reasons.append(
            "strong current trend signal"
        )

    elif trend_score >= 0.40:

        reasons.append(
            "moderate trend activity"
        )


    # --------------------------------------------------------
    # Freshness
    # --------------------------------------------------------

    if freshness_score >= 0.70:

        reasons.append(
            "the video is relatively fresh"
        )

    elif freshness_score >= 0.40:

        reasons.append(
            "the video has reasonable freshness"
        )


    # --------------------------------------------------------
    # Default explanation
    # --------------------------------------------------------

    if not reasons:

        reasons.append(
            "the video received a combined relevance score"
        )


    explanation = (
        "Recommended because "
        +
        ", ".join(
            reasons
        )
        +
        "."
    )

    return explanation


# ============================================================
# RECOMMENDATION FUNCTION
# ============================================================

def recommend_with_explanation(
    query,
    top_k=10,
    candidate_k=100
):

    print("\n" + "=" * 70)
    print(
        "QUERY:",
        query
    )
    print("=" * 70)


    # --------------------------------------------------------
    # Query embedding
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
    # FAISS retrieval
    # --------------------------------------------------------

    similarities, indices = (
        index.search(
            query_embedding,
            candidate_k
        )
    )

    similarities = similarities[0]
    indices = indices[0]


    # --------------------------------------------------------
    # Build candidates
    # --------------------------------------------------------

    candidates = []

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
        ).strip()


        matching = df[
            df["Video_ID"] == video_id
        ]


        if matching.empty:
            continue


        row = matching.iloc[0]


        keyword_score = (
            keyword_relevance(
                query,
                row["Search_Text"]
            )
        )


        candidates.append(
            {
                "Video_ID":
                    video_id,

                "Title":
                    row["Title"],

                "Channel_Name":
                    row["Channel_Name"],

                "Views":
                    row.get(
                        "Views",
                        0
                    ),

                "Likes":
                    row.get(
                        "Likes",
                        0
                    ),

                "Comments":
                    row.get(
                        "Comments",
                        0
                    ),

                "Engagement_Rate":
                    row.get(
                        "Engagement_Rate",
                        0
                    ),

                "Semantic_Similarity":
                    float(
                        similarity
                    ),

                "Keyword_Relevance":
                    keyword_score,

                "Engagement_Normalized":
                    float(
                        row[
                            "Engagement_Normalized"
                        ]
                    ),

                "Trend_Normalized":
                    float(
                        row[
                            "Trend_Normalized"
                        ]
                    ),

                "Freshness_Normalized":
                    float(
                        row[
                            "Freshness_Normalized"
                        ]
                    )
            }
        )


    results = pd.DataFrame(
        candidates
    )


    if results.empty:

        print(
            "No recommendations found."
        )

        return results


    # --------------------------------------------------------
    # Normalize semantic similarity
    # --------------------------------------------------------

    results[
        "Semantic_Normalized"
    ] = min_max_normalize(
        results[
            "Semantic_Similarity"
        ]
    )


    # ========================================================
    # HYBRID SCORE
    # ========================================================

    results[
        "Hybrid_Score"
    ] = (

        0.40
        *
        results[
            "Semantic_Normalized"
        ]

        +

        0.25
        *
        results[
            "Keyword_Relevance"
        ]

        +

        0.15
        *
        results[
            "Engagement_Normalized"
        ]

        +

        0.10
        *
        results[
            "Trend_Normalized"
        ]

        +

        0.10
        *
        results[
            "Freshness_Normalized"
        ]
    )


    # --------------------------------------------------------
    # Sort
    # --------------------------------------------------------

    results = results.sort_values(
        "Hybrid_Score",
        ascending=False
    ).head(
        candidate_k
    ).reset_index(
        drop=True
    )


    # ========================================================
    # EXPLANATIONS
    # ========================================================

    explanations = []

    for _, row in results.iterrows():

        explanations.append(
            generate_explanation(
                row,
                query
            )
        )


    results[
        "Explanation"
    ] = explanations


    # ========================================================
    # FINAL TOP K
    # ========================================================

    results = results.head(
        top_k
    ).copy()


    results[
        "Rank"
    ] = range(
        1,
        len(results) + 1
    )


    # ========================================================
    # FINAL COLUMN ORDER
    # ========================================================

    output_columns = [
        "Rank",
        "Video_ID",
        "Title",
        "Channel_Name",
        "Semantic_Similarity",
        "Keyword_Relevance",
        "Engagement_Rate",
        "Engagement_Normalized",
        "Trend_Normalized",
        "Freshness_Normalized",
        "Hybrid_Score",
        "Explanation"
    ]


    results = results[
        [
            col
            for col in output_columns
            if col in results.columns
        ]
    ]


    return results


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    query = input(
        "\nEnter your recommendation query: "
    ).strip()


    if not query:

        print(
            "\nQuery cannot be empty."
        )

        raise SystemExit(1)


    results = recommend_with_explanation(
        query=query,
        top_k=10,
        candidate_k=100
    )


    print("\n")

    print("=" * 70)
    print(
        "EXPLAINABLE RECOMMENDATIONS"
    )
    print("=" * 70)


    if results.empty:

        print(
            "\nNo recommendations found."
        )

    else:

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
                f"Engagement Score    : "
                f"{row['Engagement_Normalized']:.4f}"
            )

            print(
                f"Trend Score         : "
                f"{row['Trend_Normalized']:.4f}"
            )

            print(
                f"Freshness Score     : "
                f"{row['Freshness_Normalized']:.4f}"
            )

            print(
                f"Hybrid Score        : "
                f"{row['Hybrid_Score']:.4f}"
            )

            print(
                "Explanation         : "
                f"{row['Explanation']}"
            )


    print("\n" + "=" * 70)
    print(
        "EXPLAINABILITY COMPLETE"
    )
    print("=" * 70)
