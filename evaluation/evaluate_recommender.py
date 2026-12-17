import os
import re
import numpy as np
import pandas as pd
import faiss
import torch
import joblib

from sentence_transformers import SentenceTransformer


# ============================================================
# STEP 8 - RECOMMENDATION SYSTEM EVALUATION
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

TRAINING_FILE = os.path.join(
    BASE_DIR,
    "ranker",
    "ranker_training_data.csv"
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

INPUT_DIM_FILE = os.path.join(
    BASE_DIR,
    "ranker",
    "models",
    "input_dimension.txt"
)

OUTPUT_FILE = os.path.join(
    BASE_DIR,
    "evaluation",
    "evaluation_results.csv"
)


print("=" * 70)
print("STEP 8 - RECOMMENDATION SYSTEM EVALUATION")
print("=" * 70)


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading data...")


videos = pd.read_csv(VIDEO_FILE)

trend = pd.read_csv(TREND_FILE)

training = pd.read_csv(TRAINING_FILE)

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


print("Videos :", len(videos))
print("Trend  :", len(trend))
print("Training rows :", len(training))
print("Embeddings :", embeddings.shape)
print("FAISS vectors :", index.ntotal)


# ============================================================
# PREPARE DATA
# ============================================================

videos["Video_ID"] = (
    videos["Video_ID"]
    .astype(str)
)

trend["Video_ID"] = (
    trend["Video_ID"]
    .astype(str)
)

training["Video_ID"] = (
    training["Video_ID"]
    .astype(str)
)


# Merge videos + trend

df = videos.merge(
    trend,
    on="Video_ID",
    how="left",
    suffixes=("", "_trend")
)


# Add Ranking_Target

target_data = training[
    [
        "Video_ID",
        "Ranking_Target"
    ]
].copy()


df = df.merge(
    target_data,
    on="Video_ID",
    how="left"
)


# ============================================================
# NUMERIC COLUMNS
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
    "Snapshot_Count",

    "Ranking_Target"
]


for col in numeric_columns:

    if col in df.columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        ).fillna(0)


# ============================================================
# TEXT COLUMNS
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


age = df["Video_Age_Days"].clip(
    lower=0
)


max_age = age.max()


if max_age > 0:

    df["Freshness_Normalized"] = (
        1 -
        age / max_age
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
        .intersection(text_tokens)
    )

    return (
        len(matched)
        /
        len(query_tokens)
    )


# ============================================================
# DNN FEATURE CREATION
# ============================================================

df["Views_Score"] = (
    min_max_normalize(
        np.log1p(
            df["Views"]
        )
    )
)


df["Likes_Score"] = (
    min_max_normalize(
        np.log1p(
            df["Likes"]
        )
    )
)


df["Comments_Score"] = (
    min_max_normalize(
        np.log1p(
            df["Comments"]
        )
    )
)


df["Engagement_Score"] = (
    min_max_normalize(
        df["Engagement_Rate"]
    )
)


df["Trend_Score_Normalized"] = (
    min_max_normalize(
        df["Trend_Score"]
    )
)


df["Freshness_Score"] = (
    df["Freshness_Normalized"]
)


# ============================================================
# DNN FEATURE COLUMNS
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
# DNN MODEL
# ============================================================

class RankerDNN(
    torch.nn.Module
):

    def __init__(
        self,
        input_dim
    ):

        super().__init__()

        self.network = (
            torch.nn.Sequential(

                torch.nn.Linear(
                    input_dim,
                    64
                ),

                torch.nn.ReLU(),

                torch.nn.Dropout(
                    0.20
                ),

                torch.nn.Linear(
                    64,
                    32
                ),

                torch.nn.ReLU(),

                torch.nn.Dropout(
                    0.10
                ),

                torch.nn.Linear(
                    32,
                    16
                ),

                torch.nn.ReLU(),

                torch.nn.Linear(
                    16,
                    1
                ),

                torch.nn.Sigmoid()
            )
        )


    def forward(self, x):

        return self.network(x)


# ============================================================
# LOAD DNN
# ============================================================

with open(
    INPUT_DIM_FILE,
    "r"
) as f:

    input_dim = int(
        f.read().strip()
    )


model = RankerDNN(
    input_dim
)


model.load_state_dict(
    torch.load(
        MODEL_FILE,
        map_location="cpu"
    )
)


model.eval()


scaler = joblib.load(
    SCALER_FILE
)


# ============================================================
# LOAD SENTENCE TRANSFORMER
# ============================================================

print("\nLoading SentenceTransformer...")


embedding_model = (
    SentenceTransformer(
        "all-MiniLM-L6-v2"
    )
)


# ============================================================
# GET FAISS CANDIDATES
# ============================================================

def get_candidates(
    query,
    candidate_k=100
):

    query_embedding = (
        embedding_model.encode(
            [query],
            normalize_embeddings=True
        )
    )


    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    )


    similarities, indices = (
        index.search(
            query_embedding,
            candidate_k
        )
    )


    candidates = []


    for similarity, idx in zip(
        similarities[0],
        indices[0]
    ):

        if (
            idx < 0
            or
            idx >= len(video_ids)
        ):

            continue


        video_id = str(
            video_ids[idx]
        )


        matching = df[
            df["Video_ID"]
            ==
            video_id
        ]


        if matching.empty:

            continue


        row = matching.iloc[0]


        candidates.append({

            "Video_ID":
                video_id,

            "Semantic_Similarity":
                float(similarity),

            "Keyword_Relevance":
                keyword_relevance(
                    query,
                    row["Search_Text"]
                )
        })


    return pd.DataFrame(
        candidates
    )


# ============================================================
# FAISS RANKING
# ============================================================

def rank_faiss(
    query
):

    candidates = (
        get_candidates(query)
    )


    if candidates.empty:

        return candidates


    candidates["FAISS_Score"] = (
        candidates[
            "Semantic_Similarity"
        ]
    )


    return candidates.sort_values(
        "FAISS_Score",
        ascending=False
    ).reset_index(
        drop=True
    )


# ============================================================
# HYBRID V2 RANKING
# ============================================================

def rank_hybrid(
    query
):

    candidates = (
        get_candidates(query)
    )


    if candidates.empty:

        return candidates


    # Add ranking features

    candidate_data = df[
        [
            "Video_ID",
            "Engagement_Normalized",
            "Trend_Normalized",
            "Freshness_Normalized"
        ]
    ]


    candidates = candidates.merge(
        candidate_data,
        on="Video_ID",
        how="left"
    )


    candidates[
        "Semantic_Normalized"
    ] = min_max_normalize(
        candidates[
            "Semantic_Similarity"
        ]
    )


    candidates["Hybrid_Score"] = (

        0.40 *
        candidates[
            "Semantic_Normalized"
        ]

        +

        0.25 *
        candidates[
            "Keyword_Relevance"
        ]

        +

        0.15 *
        candidates[
            "Engagement_Normalized"
        ]

        +

        0.10 *
        candidates[
            "Trend_Normalized"
        ]

        +

        0.10 *
        candidates[
            "Freshness_Normalized"
        ]
    )


    return candidates.sort_values(
        "Hybrid_Score",
        ascending=False
    ).reset_index(
        drop=True
    )


# ============================================================
# HYBRID + DNN RANKING
# ============================================================

def rank_dnn(
    query
):

    candidates = (
        rank_hybrid(query)
    )


    if candidates.empty:

        return candidates


    # Add all DNN features

    candidates = candidates.merge(
        df[
            [
                "Video_ID"
            ]
            +
            feature_columns
        ],
        on="Video_ID",
        how="left"
    )


    X = candidates[
        feature_columns
    ].copy()


    # IMPORTANT:
    # Convert DataFrame to NumPy
    # to avoid sklearn feature-name warning

    X_scaled = scaler.transform(
        X.values
    )


    X_tensor = torch.tensor(
        X_scaled,
        dtype=torch.float32
    )


    with torch.no_grad():

        dnn_scores = (
            model(
                X_tensor
            )
            .numpy()
            .flatten()
        )


    candidates[
        "DNN_Score"
    ] = dnn_scores


    candidates[
        "Final_Score"
    ] = (

        0.60 *
        candidates[
            "Hybrid_Score"
        ]

        +

        0.40 *
        candidates[
            "DNN_Score"
        ]
    )


    return candidates.sort_values(
        "Final_Score",
        ascending=False
    ).reset_index(
        drop=True
    )


# ============================================================
# ATTACH RELEVANCE TARGET
# ============================================================

def attach_target(
    result
):

    if result.empty:

        return result


    # Always remove Ranking_Target
    # if already present.

    if "Ranking_Target" in result.columns:

        result = result.drop(
            columns=[
                "Ranking_Target"
            ]
        )


    target_lookup = df[
        [
            "Video_ID",
            "Ranking_Target"
        ]
    ].drop_duplicates(
        subset=["Video_ID"]
    )


    result = result.merge(
        target_lookup,
        on="Video_ID",
        how="left"
    )


    result[
        "Ranking_Target"
    ] = result[
        "Ranking_Target"
    ].fillna(0)


    return result


# ============================================================
# EVALUATION METRICS
# ============================================================

def precision_at_k(
    result,
    k=10
):

    if result.empty:

        return 0.0


    relevance = (
        result
        .head(k)
        [
            "Ranking_Target"
        ]
        .values
    )


    threshold = (
        df[
            "Ranking_Target"
        ]
        .median()
    )


    relevant = (
        relevance >= threshold
    )


    return float(
        np.mean(relevant)
    )


def recall_at_k(
    result,
    k=10
):

    if result.empty:

        return 0.0


    threshold = (
        df[
            "Ranking_Target"
        ]
        .median()
    )


    retrieved = (
        result
        .head(k)
        [
            "Ranking_Target"
        ]
        .values
        >= threshold
    )


    total_relevant = np.sum(
        df[
            "Ranking_Target"
        ]
        .values
        >= threshold
    )


    if total_relevant == 0:

        return 0.0


    return float(
        np.sum(retrieved)
        /
        total_relevant
    )


def dcg(
    relevance
):

    relevance = np.asarray(
        relevance,
        dtype=float
    )


    if len(relevance) == 0:

        return 0.0


    gains = (
        2 ** relevance - 1
    )


    discounts = np.log2(
        np.arange(
            2,
            len(relevance) + 2
        )
    )


    return float(
        np.sum(
            gains /
            discounts
        )
    )


def ndcg_at_k(
    result,
    k=10
):

    if result.empty:

        return 0.0


    relevance = (
        result
        .head(k)
        [
            "Ranking_Target"
        ]
        .values
    )


    ideal = (
        np.sort(
            df[
                "Ranking_Target"
            ]
            .values
        )[::-1][:k]
    )


    actual_dcg = dcg(
        relevance
    )


    ideal_dcg = dcg(
        ideal
    )


    if ideal_dcg == 0:

        return 0.0


    return float(
        actual_dcg
        /
        ideal_dcg
    )


def mrr_at_k(
    result,
    k=10
):

    if result.empty:

        return 0.0


    threshold = (
        df[
            "Ranking_Target"
        ]
        .median()
    )


    relevance = (
        result
        .head(k)
        [
            "Ranking_Target"
        ]
        .values
    )


    for rank, score in enumerate(
        relevance,
        start=1
    ):

        if score >= threshold:

            return 1.0 / rank


    return 0.0


# ============================================================
# TEST QUERIES
# ============================================================

test_queries = [

    "movie trailer",

    "technology news",

    "music",

    "sports",

    "gaming",

    "bollywood",

    "news",

    "entertainment",

    "cricket",

    "AI technology"
]


# ============================================================
# RUN EVALUATION
# ============================================================

all_results = []


print("\n")
print("Evaluation Queries:")
print("-" * 70)


for query in test_queries:

    print(
        f"Evaluating: {query}"
    )


    # --------------------------------------------------------
    # FAISS
    # --------------------------------------------------------

    faiss_result = (
        rank_faiss(query)
    )


    faiss_result = (
        attach_target(
            faiss_result
        )
    )


    # --------------------------------------------------------
    # HYBRID
    # --------------------------------------------------------

    hybrid_result = (
        rank_hybrid(query)
    )


    hybrid_result = (
        attach_target(
            hybrid_result
        )
    )


    # --------------------------------------------------------
    # DNN
    # --------------------------------------------------------

    dnn_result = (
        rank_dnn(query)
    )


    dnn_result = (
        attach_target(
            dnn_result
        )
    )


    # --------------------------------------------------------
    # METHODS
    # --------------------------------------------------------

    methods = {

        "FAISS":
            faiss_result,

        "Hybrid V2":
            hybrid_result,

        "Hybrid + DNN":
            dnn_result
    }


    # --------------------------------------------------------
    # CALCULATE METRICS
    # --------------------------------------------------------

    for method, result in (
        methods.items()
    ):

        all_results.append({

            "Query":
                query,

            "Method":
                method,

            "Precision@10":
                precision_at_k(
                    result,
                    10
                ),

            "Recall@10":
                recall_at_k(
                    result,
                    10
                ),

            "NDCG@10":
                ndcg_at_k(
                    result,
                    10
                ),

            "MRR@10":
                mrr_at_k(
                    result,
                    10
                )
        })


# ============================================================
# CREATE RESULTS DATAFRAME
# ============================================================

results_df = pd.DataFrame(
    all_results
)


# ============================================================
# DISPLAY DETAILED RESULTS
# ============================================================

print("\n")

print("=" * 70)

print(
    "EVALUATION RESULTS"
)

print("=" * 70)


print(
    results_df.to_string(
        index=False
    )
)


# ============================================================
# AVERAGE RESULTS
# ============================================================

print("\n")

print("=" * 70)

print(
    "AVERAGE PERFORMANCE"
)

print("=" * 70)


average_results = (
    results_df
    .groupby("Method")
    [
        [
            "Precision@10",
            "Recall@10",
            "NDCG@10",
            "MRR@10"
        ]
    ]
    .mean()
    .round(4)
)


print(
    average_results
)


# ============================================================
# SAVE RESULTS
# ============================================================

os.makedirs(
    os.path.dirname(
        OUTPUT_FILE
    ),
    exist_ok=True
)


results_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# COMPLETE
# ============================================================

print("\n")

print("=" * 70)

print(
    "EVALUATION COMPLETE"
)

print("=" * 70)

print(
    "\nResults saved to:"
)

print(
    OUTPUT_FILE
)