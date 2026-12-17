import os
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
print("STEP 5 - HYBRID RECOMMENDATION RANKER")
print("=" * 70)

print("\nLoading video data...")

videos = pd.read_csv(VIDEO_FILE)
trend = pd.read_csv(TREND_FILE)

embeddings = np.load(EMBEDDING_FILE)
video_ids = np.load(VIDEO_ID_FILE, allow_pickle=True)

index = faiss.read_index(FAISS_FILE)

print("Videos       :", len(videos))
print("Trend rows   :", len(trend))
print("Embeddings   :", embeddings.shape)
print("FAISS vectors:", index.ntotal)


# ============================================================
# MERGE TREND FEATURES
# ============================================================

print("\nMerging trend features...")

# Make sure IDs have the same type
videos["Video_ID"] = videos["Video_ID"].astype(str)
trend["Video_ID"] = trend["Video_ID"].astype(str)

df = videos.merge(
    trend,
    on="Video_ID",
    how="left",
    suffixes=("", "_trend")
)

print("Merged rows :", len(df))


# ============================================================
# HANDLE MISSING TREND VALUES
# ============================================================

trend_columns = [
    "View_Growth",
    "Like_Growth",
    "Comment_Growth",
    "View_Velocity",
    "Like_Velocity",
    "Comment_Velocity",
    "Historical_Engagement_Rate",
    "Trend_Score",
    "History_Days",
    "Snapshot_Count"
]

for col in trend_columns:
    if col in df.columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        ).fillna(0)


# ============================================================
# NORMALIZATION FUNCTION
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


# ============================================================
# NORMALIZE RANKING FEATURES
# ============================================================

print("\nPreparing ranking features...")

df["Engagement_Normalized"] = min_max_normalize(
    df["Engagement_Rate"]
)

df["Views_Normalized"] = min_max_normalize(
    df["Log_Views"]
)

df["Trend_Normalized"] = min_max_normalize(
    df["Trend_Score"]
)

# Freshness:
# Newer videos receive a higher score.

if "Video_Age_Days" in df.columns:

    age = pd.to_numeric(
        df["Video_Age_Days"],
        errors="coerce"
    ).fillna(0)

    max_age = age.max()

    if max_age > 0:
        df["Freshness_Normalized"] = 1 - (
            age / max_age
        )
    else:
        df["Freshness_Normalized"] = 0.5

else:

    df["Freshness_Normalized"] = 0.5


# ============================================================
# CREATE VIDEO LOOKUP
# ============================================================

video_lookup = {}

for i, vid in enumerate(video_ids):

    video_lookup[str(vid)] = i


# ============================================================
# LOAD SENTENCE TRANSFORMER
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
    candidate_k=50
):

    print("\n" + "=" * 70)
    print("QUERY:", query)
    print("=" * 70)

    # --------------------------------------------------------
    # CREATE QUERY EMBEDDING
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

    # --------------------------------------------------------
    # BUILD CANDIDATE LIST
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

        video_id = str(video_ids[idx])

        matching_rows = df[
            df["Video_ID"] == video_id
        ]

        if matching_rows.empty:
            continue

        row = matching_rows.iloc[0]

        candidate = {
            "Video_ID": video_id,
            "Title": row.get("Title", ""),
            "Channel_Name": row.get(
                "Channel_Name",
                ""
            ),
            "Views": row.get(
                "Views",
                0
            ),
            "Likes": row.get(
                "Likes",
                0
            ),
            "Comments": row.get(
                "Comments",
                0
            ),
            "Engagement_Rate": row.get(
                "Engagement_Rate",
                0
            ),
            "Semantic_Similarity": float(
                similarity
            ),
            "Engagement_Normalized": row[
                "Engagement_Normalized"
            ],
            "Trend_Normalized": row[
                "Trend_Normalized"
            ],
            "Freshness_Normalized": row[
                "Freshness_Normalized"
            ]
        }

        candidates.append(candidate)

    results = pd.DataFrame(candidates)

    if results.empty:
        print("No recommendations found.")
        return results

    # --------------------------------------------------------
    # NORMALIZE SEMANTIC SIMILARITY
    # --------------------------------------------------------

    results["Semantic_Normalized"] = min_max_normalize(
        results["Semantic_Similarity"]
    )

    # --------------------------------------------------------
    # HYBRID SCORE
    # --------------------------------------------------------

    results["Hybrid_Score"] = (

        0.50 *
        results["Semantic_Normalized"]

        +

        0.20 *
        results["Engagement_Normalized"]

        +

        0.20 *
        results["Trend_Normalized"]

        +

        0.10 *
        results["Freshness_Normalized"]
    )

    # --------------------------------------------------------
    # FINAL RANKING
    # --------------------------------------------------------

    results = results.sort_values(
        "Hybrid_Score",
        ascending=False
    )

    results = results.head(top_k)

    results["Rank"] = range(
        1,
        len(results) + 1
    )

    # --------------------------------------------------------
    # COLUMN ORDER
    # --------------------------------------------------------

    results = results[
        [
            "Rank",
            "Video_ID",
            "Title",
            "Channel_Name",
            "Semantic_Similarity",
            "Engagement_Rate",
            "Trend_Normalized",
            "Freshness_Normalized",
            "Hybrid_Score"
        ]
    ]

    return results


# ============================================================
# TEST RECOMMENDATION SYSTEM
# ============================================================

if __name__ == "__main__":

    query = input(
        "\nEnter your recommendation query: "
    )

    results = recommend(
        query=query,
        top_k=10,
        candidate_k=50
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