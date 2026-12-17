import numpy as np
import pandas as pd

from pathlib import Path


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

HISTORY_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "video_history.csv"
)

OUTPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "video_trend_features.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("STEP 4 - TREND FEATURE GENERATION")
print("=" * 70)

df = pd.read_csv(HISTORY_FILE)

print(f"\nHistorical records : {len(df)}")


# ============================================================
# DATE CONVERSION
# ============================================================

df["Collection_Date"] = pd.to_datetime(
    df["Collection_Date"],
    errors="coerce"
)



# ============================================================
# NUMERIC CONVERSION
# ============================================================

numeric_columns = [
    "Views",
    "Likes",
    "Comments"
]

for column in numeric_columns:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    ).fillna(0)


# ============================================================
# SORT HISTORY
# ============================================================

df = df.sort_values(
    [
        "Video_ID",
        "Collection_Date"
    ]
)


# ============================================================
# CREATE TREND FEATURES
# ============================================================

trend_records = []


for video_id, group in df.groupby(
    "Video_ID"
):

    group = group.sort_values(
        "Collection_Date"
    )

    first = group.iloc[0]

    last = group.iloc[-1]


    # --------------------------------------------------------
    # INITIAL VALUES
    # --------------------------------------------------------

    initial_views = float(
        first["Views"]
    )

    initial_likes = float(
        first["Likes"]
    )

    initial_comments = float(
        first["Comments"]
    )


    # --------------------------------------------------------
    # FINAL VALUES
    # --------------------------------------------------------

    final_views = float(
        last["Views"]
    )

    final_likes = float(
        last["Likes"]
    )

    final_comments = float(
        last["Comments"]
    )


    # --------------------------------------------------------
    # GROWTH
    # --------------------------------------------------------

    view_growth = (
        (final_views - initial_views)
        /
        max(initial_views, 1)
    )

    like_growth = (
        (final_likes - initial_likes)
        /
        max(initial_likes, 1)
    )

    comment_growth = (
        (final_comments - initial_comments)
        /
        max(initial_comments, 1)
    )


    # --------------------------------------------------------
    # TIME DIFFERENCE
    # --------------------------------------------------------

    if (
        pd.notna(first["Collection_Date"])
        and
        pd.notna(last["Collection_Date"])
    ):

        days = (
            last["Collection_Date"]
            -
            first["Collection_Date"]
        ).days

    else:

        days = 0


    days = max(days, 1)


    # --------------------------------------------------------
    # VELOCITY
    # --------------------------------------------------------

    view_velocity = (
        final_views
        -
        initial_views
    ) / days


    like_velocity = (
        final_likes
        -
        initial_likes
    ) / days


    comment_velocity = (
        final_comments
        -
        initial_comments
    ) / days


    # --------------------------------------------------------
    # ENGAGEMENT
    # --------------------------------------------------------

    engagement_rate = (
        final_likes
        +
        final_comments
    ) / max(
        final_views,
        1
    )


    # --------------------------------------------------------
    # TREND SCORE
    # --------------------------------------------------------

    trend_score = (
        0.50 * view_growth
        +
        0.30 * like_growth
        +
        0.20 * comment_growth
    )


    # --------------------------------------------------------
    # RECORD
    # --------------------------------------------------------

    trend_records.append({

        "Video_ID": video_id,

        "View_Growth": view_growth,

        "Like_Growth": like_growth,

        "Comment_Growth": comment_growth,

        "View_Velocity": view_velocity,

        "Like_Velocity": like_velocity,

        "Comment_Velocity": comment_velocity,

        "Historical_Engagement_Rate":
            engagement_rate,

        "Trend_Score": trend_score,

        "History_Days": days,

        "Snapshot_Count": len(group)

    })


# ============================================================
# CREATE DATAFRAME
# ============================================================

trend_df = pd.DataFrame(
    trend_records
)


# ============================================================
# CLEAN EXTREME VALUES
# ============================================================

trend_numeric_columns = [
    "View_Growth",
    "Like_Growth",
    "Comment_Growth",
    "View_Velocity",
    "Like_Velocity",
    "Comment_Velocity",
    "Historical_Engagement_Rate",
    "Trend_Score"
]


for column in trend_numeric_columns:

    trend_df[column] = (
        trend_df[column]
        .replace(
            [np.inf, -np.inf],
            np.nan
        )
        .fillna(0)
    )


# ============================================================
# CLIP EXTREME VALUES
# ============================================================

for column in [
    "View_Growth",
    "Like_Growth",
    "Comment_Growth",
    "Trend_Score"
]:

    lower = trend_df[column].quantile(
        0.01
    )

    upper = trend_df[column].quantile(
        0.99
    )

    trend_df[column] = (
        trend_df[column]
        .clip(
            lower,
            upper
        )
    )


# ============================================================
# SAVE
# ============================================================

trend_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("TREND FEATURES CREATED")
print("=" * 70)

print(
    f"\nVideos with trend data : "
    f"{len(trend_df)}"
)

print(
    f"Features created       : "
    f"{len(trend_df.columns) - 1}"
)

print("\nColumns:")

for column in trend_df.columns:

    print(
        f"  - {column}"
    )

print("\nSaved to:")

print(
    OUTPUT_FILE
)

print("\n" + "=" * 70)