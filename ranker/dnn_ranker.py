import os
import re

import numpy as np
import pandas as pd
import faiss
import torch
import torch.nn as nn
import joblib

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

MODEL_FILE = os.path.join(
    BASE_DIR,
    "ranker",
    "models",
    "dnn_ranker.pt"
)

SCALER_FILE = os.path.join(
    BASE_DIR,
    "ranker",
    "models",
    "ranker_scaler.joblib"
)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("STEP 7.3 - DNN + HYBRID RECOMMENDATION RANKER")
print("=" * 70)

print("\nDevice :", device)


# ============================================================
# LOAD DATA
# ============================================================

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


print("\nVideos        :", len(videos))
print("Trend rows    :", len(trend))
print("Embeddings    :", embeddings.shape)
print("FAISS vectors :", index.ntotal)


# ============================================================
# MERGE DATA
# ============================================================

videos["Video_ID"] = videos[
    "Video_ID"
].astype(str)

trend["Video_ID"] = trend[
    "Video_ID"
].astype(str)

df = videos.merge(
    trend,
    on="Video_ID",
    how="left",
    suffixes=("", "_trend")
)


print("Merged rows   :", len(df))


# ============================================================
# NUMERIC CLEANING
# ============================================================

numeric_columns = [
    "Views",
    "Likes",
    "Comments",
    "Like_Rate",
    "Comment_Rate",
    "Engagement_Rate",
    "Log_Views",
    "Log_Likes",
    "Log_Comments",
    "Video_Age_Days",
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


for col in numeric_columns:

    if col not in df.columns:

        df[col] = 0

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

    if col not in df.columns:

        df[col] = ""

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

    minimum = series.min()
    maximum = series.max()

    if maximum == minimum:

        return pd.Series(
            np.ones(len(series)) * 0.5,
            index=series.index
        )

    return (
        (series - minimum)
        /
        (maximum - minimum)
    )


df["Engagement_Normalized"] = (
    min_max_normalize(
        df["Engagement_Rate"]
    )
)


df["Trend_Normalized"] = (
    min_max_normalize(
        df["Trend_Score"]
    )
)


# ============================================================
# FRESHNESS
# ============================================================

age = df[
    "Video_Age_Days"
].clip(
    lower=0
)

max_age = age.max()

if max_age > 0:

    df["Freshness_Normalized"] = (
        1 - age / max_age
    )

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
        or not text_tokens
    ):

        return 0.0

    matched = (
        query_tokens.intersection(
            text_tokens
        )
    )

    return (
        len(matched)
        /
        len(query_tokens)
    )


# ============================================================
# DNN MODEL
# ============================================================

class DNNRanker(nn.Module):

    def __init__(
        self,
        input_size
    ):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(
                input_size,
                64
            ),

            nn.ReLU(),

            nn.Dropout(
                0.20
            ),

            nn.Linear(
                64,
                32
            ),

            nn.ReLU(),

            nn.Dropout(
                0.10
            ),

            nn.Linear(
                32,
                16
            ),

            nn.ReLU(),

            nn.Linear(
                16,
                1
            ),

            nn.Sigmoid()
        )


    def forward(self, x):

        return self.network(x)


# ============================================================
# DNN FEATURES
# ============================================================

feature_columns = [

    "Views",
    "Likes",
    "Comments",
    "Like_Rate",
    "Comment_Rate",
    "Engagement_Rate",
    "Log_Views",
    "Log_Likes",
    "Log_Comments",
    "Video_Age_Days",
    "View_Growth",
    "Like_Growth",
    "Comment_Growth",
    "View_Velocity",
    "Like_Velocity",
    "Comment_Velocity",
    "Historical_Engagement_Rate",
    "Trend_Score",
    "History_Days",
    "Snapshot_Count",
    "Views_Score",
    "Likes_Score",
    "Comments_Score",
    "Engagement_Score",
    "Trend_Score_Normalized",
    "Freshness_Score"
]


# ============================================================
# CREATE DNN-REQUIRED FEATURES
# ============================================================

df["Views_Log_Normalized"] = np.log1p(
    df["Views"].clip(
        lower=0
    )
)

df["Likes_Log_Normalized"] = np.log1p(
    df["Likes"].clip(
        lower=0
    )
)

df["Comments_Log_Normalized"] = np.log1p(
    df["Comments"].clip(
        lower=0
    )
)


df["Views_Score"] = min_max_normalize(
    df["Views_Log_Normalized"]
)

df["Likes_Score"] = min_max_normalize(
    df["Likes_Log_Normalized"]
)

df["Comments_Score"] = min_max_normalize(
    df["Comments_Log_Normalized"]
)

df["Engagement_Score"] = min_max_normalize(
    df["Engagement_Rate"]
)

df["Trend_Score_Normalized"] = min_max_normalize(
    df["Trend_Score"]
)

df["Freshness_Score"] = (
    1 -
    min_max_normalize(
        df["Video_Age_Days"]
    )
)


# ============================================================
# LOAD SCALER
# ============================================================

print("\nLoading DNN scaler...")

scaler = joblib.load(
    SCALER_FILE
)

print("Scaler loaded.")


# ============================================================
# LOAD DNN
# ============================================================

print("Loading DNN model...")

dnn_model = DNNRanker(
    input_size=len(
        feature_columns
    )
)

dnn_model.load_state_dict(
    torch.load(
        MODEL_FILE,
        map_location=device
    )
)

dnn_model = dnn_model.to(
    device
)

dnn_model.eval()

print("DNN model loaded.")


# ============================================================
# LOAD SENTENCE TRANSFORMER
# ============================================================

print("\nLoading Sentence Transformer...")

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("Sentence Transformer loaded.")


# ============================================================
# RECOMMENDATION FUNCTION
# ============================================================

def recommend(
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

            "Video_ID":
                video_id,

            "Title":
                row["Title"],

            "Channel_Name":
                row["Channel_Name"],

            "Views":
                row["Views"],

            "Likes":
                row["Likes"],

            "Comments":
                row["Comments"],

            "Engagement_Rate":
                row["Engagement_Rate"],

            "Semantic_Similarity":
                float(similarity),

            "Keyword_Relevance":
                keyword_score,

            "Engagement_Normalized":
                row[
                    "Engagement_Normalized"
                ],

            "Trend_Normalized":
                row[
                    "Trend_Normalized"
                ],

            "Freshness_Normalized":
                row[
                    "Freshness_Normalized"
                ],

            "Video_Age_Days":
                row[
                    "Video_Age_Days"
                ]
        })


    results = pd.DataFrame(
        candidates
    )


    if results.empty:

        print(
            "No recommendations found."
        )

        return results


    # --------------------------------------------------------
    # SEMANTIC NORMALIZATION
    # --------------------------------------------------------

    results[
        "Semantic_Normalized"
    ] = min_max_normalize(
        results[
            "Semantic_Similarity"
        ]
    )


    # --------------------------------------------------------
    # HYBRID V2 SCORE
    # --------------------------------------------------------

    results[
        "Hybrid_Score"
    ] = (

        0.40 *
        results[
            "Semantic_Normalized"
        ]

        +

        0.25 *
        results[
            "Keyword_Relevance"
        ]

        +

        0.15 *
        results[
            "Engagement_Normalized"
        ]

        +

        0.10 *
        results[
            "Trend_Normalized"
        ]

        +

        0.10 *
        results[
            "Freshness_Normalized"
        ]
    )


    # --------------------------------------------------------
    # DNN FEATURES FOR CANDIDATES
    # --------------------------------------------------------

    candidate_rows = []


    for video_id in results[
        "Video_ID"
    ]:

        row = df[
            df["Video_ID"] == video_id
        ].iloc[0]

        candidate_rows.append(
            row
        )


    candidate_df = pd.DataFrame(
        candidate_rows
    ).reset_index(
        drop=True
    )


    X_candidates = candidate_df[
        feature_columns
    ].copy()


    X_candidates = X_candidates.replace(
        [np.inf, -np.inf],
        0
    )

    X_candidates = X_candidates.fillna(
        0
    )


    X_candidates = X_candidates.astype(
        np.float32
    )


    # --------------------------------------------------------
    # SCALE FEATURES
    # --------------------------------------------------------

    X_scaled = scaler.transform(
        X_candidates.values
    )


    # --------------------------------------------------------
    # DNN PREDICTION
    # --------------------------------------------------------

    X_tensor = torch.tensor(
        X_scaled,
        dtype=torch.float32
    ).to(device)


    with torch.no_grad():

        dnn_scores = dnn_model(
            X_tensor
        ).cpu().numpy().flatten()


    results[
        "DNN_Score"
    ] = dnn_scores


    # --------------------------------------------------------
    # FINAL SCORE
    # --------------------------------------------------------

    results[
        "Final_Score"
    ] = (

        0.60 *
        results[
            "Hybrid_Score"
        ]

        +

        0.40 *
        results[
            "DNN_Score"
        ]
    )


    # --------------------------------------------------------
    # FINAL SORTING
    # --------------------------------------------------------

    results = results.sort_values(
        "Final_Score",
        ascending=False
    )


    results = results.head(
        top_k
    ).copy()


    results[
        "Rank"
    ] = range(
        1,
        len(results) + 1
    )


    # --------------------------------------------------------
    # OUTPUT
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
            "Hybrid_Score",
            "DNN_Score",
            "Final_Score"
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
    print("FINAL DNN-RERANKED RECOMMENDATIONS")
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

            print(
                f"DNN Score           : "
                f"{row['DNN_Score']:.4f}"
            )

            print(
                f"Final Score         : "
                f"{row['Final_Score']:.4f}"
            )


    print("\n" + "=" * 70)
    print("DNN RERANKING COMPLETE")
    print("=" * 70)