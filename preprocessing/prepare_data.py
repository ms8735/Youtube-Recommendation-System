import pandas as pd
import numpy as np
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

RAW_FILE = BASE_DIR / "data" / "raw" / "Master_YouTube_Data.xlsx"

PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 60)
print("LOADING DATA")
print("=" * 60)

df = pd.read_excel(RAW_FILE)

print(f"Original rows: {len(df)}")
print(f"Original columns: {len(df.columns)}")


# ============================================================
# DATETIME CONVERSION
# ============================================================

df["Collection_Date"] = pd.to_datetime(
    df["Collection_Date"],
    errors="coerce",
    utc=True
)

df["Published_Date"] = pd.to_datetime(
    df["Published_Date"],
    errors="coerce",
    utc=True
)


# ============================================================
# REMOVE USELESS COLUMN
# ============================================================

# Favorite_Count is zero for all records
if "Favorite_Count" in df.columns:
    if df["Favorite_Count"].nunique() <= 1:
        print("Removing Favorite_Count: no variation")
        df.drop(columns=["Favorite_Count"], inplace=True)


# ============================================================
# TEXT CLEANING
# ============================================================

text_columns = [
    "Title",
    "Channel_Name",
    "Description",
    "Tags"
]

for col in text_columns:
    if col in df.columns:
        df[col] = df[col].fillna("").astype(str).str.strip()


# ============================================================
# NUMERIC CLEANING
# ============================================================

numeric_columns = [
    "Views",
    "Likes",
    "Comments"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    ).fillna(0)


# ============================================================
# SORT BY VIDEO AND COLLECTION DATE
# ============================================================

df = df.sort_values(
    ["Video_ID", "Collection_Date"]
)


# ============================================================
# CREATE VIDEO HISTORY DATASET
# ============================================================

history_columns = [
    "Video_ID",
    "Collection_Date",
    "Views",
    "Likes",
    "Comments"
]

history = df[history_columns].copy()

history.to_csv(
    PROCESSED_DIR / "video_history.csv",
    index=False
)


# ============================================================
# CREATE MASTER VIDEO DATASET
# ============================================================

# Keep latest snapshot for each video
videos = (
    df.sort_values("Collection_Date")
      .drop_duplicates(
          subset="Video_ID",
          keep="last"
      )
      .copy()
)


# ============================================================
# VIDEO AGE
# ============================================================

videos["Video_Age_Days"] = (
    videos["Collection_Date"]
    - videos["Published_Date"]
).dt.total_seconds() / 86400

videos["Video_Age_Days"] = (
    videos["Video_Age_Days"]
    .clip(lower=0)
)


# ============================================================
# ENGAGEMENT FEATURES
# ============================================================

videos["Like_Rate"] = np.where(
    videos["Views"] > 0,
    videos["Likes"] / videos["Views"],
    0
)

videos["Comment_Rate"] = np.where(
    videos["Views"] > 0,
    videos["Comments"] / videos["Views"],
    0
)

videos["Engagement_Rate"] = np.where(
    videos["Views"] > 0,
    (videos["Likes"] + videos["Comments"])
    / videos["Views"],
    0
)


# ============================================================
# LOG FEATURES
# ============================================================

videos["Log_Views"] = np.log1p(videos["Views"])
videos["Log_Likes"] = np.log1p(videos["Likes"])
videos["Log_Comments"] = np.log1p(videos["Comments"])


# ============================================================
# TEXT FIELD FOR NLP
# ============================================================

videos["Combined_Text"] = (
    videos["Title"]
    + " "
    + videos["Description"]
    + " "
    + videos["Tags"]
    + " "
    + videos["Channel_Name"]
)


# ============================================================
# SAVE
# ============================================================

output_file = PROCESSED_DIR / "videos_clean.csv"

videos.to_csv(
    output_file,
    index=False
)


# ============================================================
# REPORT
# ============================================================

print()
print("=" * 60)
print("PREPROCESSING COMPLETE")
print("=" * 60)

print(f"Original records : {len(df)}")
print(f"Unique videos    : {videos['Video_ID'].nunique()}")
print(f"History records  : {len(history)}")

print()
print("Missing values:")

print(
    videos[
        [
            "Title",
            "Description",
            "Tags"
        ]
    ].isna().sum()
)

print()
print(f"Saved:")
print(output_file)
print(PROCESSED_DIR / "video_history.csv")