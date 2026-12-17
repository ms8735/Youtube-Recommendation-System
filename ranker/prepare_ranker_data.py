import os
import numpy as np
import pandas as pd


BASE_DIR = r"D:\Sem-3\youtube_recommendation"

VIDEO_FILE = os.path.join(
    BASE_DIR, "data", "processed", "videos_clean.csv"
)

TREND_FILE = os.path.join(
    BASE_DIR, "data", "processed", "video_trend_features.csv"
)

OUTPUT_FILE = os.path.join(
    BASE_DIR, "ranker", "ranker_training_data.csv"
)


print("=" * 70)
print("STEP 7 - PREPARING DNN RANKER DATA")
print("=" * 70)


# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------

videos = pd.read_csv(VIDEO_FILE)
trend = pd.read_csv(TREND_FILE)

videos["Video_ID"] = videos["Video_ID"].astype(str)
trend["Video_ID"] = trend["Video_ID"].astype(str)

print("\nVideos :", len(videos))
print("Trend  :", len(trend))


# ------------------------------------------------------------
# MERGE
# ------------------------------------------------------------

df = videos.merge(
    trend,
    on="Video_ID",
    how="left",
    suffixes=("", "_trend")
)


# ------------------------------------------------------------
# NUMERIC FEATURES
# ------------------------------------------------------------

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
    "Snapshot_Count"
]


for col in feature_columns:

    if col not in df.columns:

        print(
            f"WARNING: {col} not found. "
            f"Creating zero column."
        )

        df[col] = 0

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    ).fillna(0)


# ------------------------------------------------------------
# LOG SCALE LARGE VALUES
# ------------------------------------------------------------

df["Views_Log_Normalized"] = np.log1p(
    df["Views"].clip(lower=0)
)

df["Likes_Log_Normalized"] = np.log1p(
    df["Likes"].clip(lower=0)
)

df["Comments_Log_Normalized"] = np.log1p(
    df["Comments"].clip(lower=0)
)


# ------------------------------------------------------------
# NORMALIZATION
# ------------------------------------------------------------

def normalize(series):

    minimum = series.min()
    maximum = series.max()

    if maximum == minimum:

        return pd.Series(
            0.5,
            index=series.index
        )

    return (
        (series - minimum)
        /
        (maximum - minimum)
    )


df["Views_Score"] = normalize(
    df["Views_Log_Normalized"]
)

df["Likes_Score"] = normalize(
    df["Likes_Log_Normalized"]
)

df["Comments_Score"] = normalize(
    df["Comments_Log_Normalized"]
)

df["Engagement_Score"] = normalize(
    df["Engagement_Rate"]
)

df["Trend_Score_Normalized"] = normalize(
    df["Trend_Score"]
)

df["Freshness_Score"] = 1 - normalize(
    df["Video_Age_Days"]
)


# ------------------------------------------------------------
# DNN TRAINING TARGET
# ------------------------------------------------------------

# This is an engineered ranking target.
#
# It combines popularity, engagement, trend and freshness.
#
# IMPORTANT:
# Trend_Score itself is NOT used directly in the target
# with the same weight as the input feature to avoid making
# the target simply equal to one input column.

df["Ranking_Target"] = (

    0.30 * df["Views_Score"]

    +

    0.25 * df["Engagement_Score"]

    +

    0.25 * df["Trend_Score_Normalized"]

    +

    0.10 * df["Likes_Score"]

    +

    0.05 * df["Comments_Score"]

    +

    0.05 * df["Freshness_Score"]

)


# ------------------------------------------------------------
# CLIP TARGET
# ------------------------------------------------------------

df["Ranking_Target"] = df[
    "Ranking_Target"
].clip(
    0,
    1
)


# ------------------------------------------------------------
# SELECT DATA
# ------------------------------------------------------------

output_columns = [
    "Video_ID",
    "Title",
    "Channel_Name"
] + feature_columns + [
    "Views_Score",
    "Likes_Score",
    "Comments_Score",
    "Engagement_Score",
    "Trend_Score_Normalized",
    "Freshness_Score",
    "Ranking_Target"
]


training_data = df[
    output_columns
].copy()


# ------------------------------------------------------------
# REMOVE INVALID VALUES
# ------------------------------------------------------------

training_data = training_data.replace(
    [np.inf, -np.inf],
    0
)

training_data = training_data.fillna(0)


# ------------------------------------------------------------
# SAVE
# ------------------------------------------------------------

training_data.to_csv(
    OUTPUT_FILE,
    index=False
)


# ------------------------------------------------------------
# SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("DNN TRAINING DATA READY")
print("=" * 70)

print(
    "Training videos :",
    len(training_data)
)

print(
    "Feature count   :",
    len(feature_columns) + 6
)

print(
    "Target          : Ranking_Target"
)

print(
    "\nSaved:"
)

print(
    OUTPUT_FILE
)

print("\n" + "=" * 70)