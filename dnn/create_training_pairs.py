import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = (
    BASE_DIR / "data" / "processed" / "videos_clean.csv"
)

EMBEDDINGS_FILE = (
    BASE_DIR / "embeddings" / "video_embeddings.npy"
)

OUTPUT_DIR = BASE_DIR / "dnn"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("STEP 4 - DNN TRAINING DATA GENERATION")
print("=" * 70)

df = pd.read_csv(DATA_FILE)

embeddings = np.load(EMBEDDINGS_FILE)

print(f"\nVideos       : {len(df)}")
print(f"Embeddings   : {embeddings.shape}")


# ============================================================
# NORMALIZE TAGS
# ============================================================

def normalize_tags(value):

    if pd.isna(value):
        return set()

    value = str(value).lower()

    for separator in ["|", ",", ";"]:
        value = value.replace(separator, ",")

    return {
        tag.strip()
        for tag in value.split(",")
        if tag.strip()
    }


tag_sets = [
    normalize_tags(value)
    for value in df["Tags"]
]


# ============================================================
# TAG OVERLAP
# ============================================================

def tag_overlap(tags_a, tags_b):

    if not tags_a or not tags_b:
        return 0.0

    intersection = len(
        tags_a.intersection(tags_b)
    )

    union = len(
        tags_a.union(tags_b)
    )

    if union == 0:
        return 0.0

    return intersection / union


# ============================================================
# VIDEO-LEVEL SPLIT
# ============================================================

n = len(df)

video_indices = np.arange(n)

train_videos, temp_videos = train_test_split(
    video_indices,
    test_size=0.30,
    random_state=42
)

val_videos, test_videos = train_test_split(
    temp_videos,
    test_size=0.50,
    random_state=42
)


print("\nVideo-level split:")

print(
    f"Training videos   : {len(train_videos)}"
)

print(
    f"Validation videos : {len(val_videos)}"
)

print(
    f"Testing videos    : {len(test_videos)}"
)


# ============================================================
# GENERATE PAIRS
# ============================================================

def generate_pairs(video_indices, max_pairs_per_video=5):

    positive_pairs = []
    negative_pairs = []

    for i in video_indices:

        candidates = []

        for j in video_indices:

            if i == j:
                continue

            overlap = tag_overlap(
                tag_sets[i],
                tag_sets[j]
            )

            similarity = float(
                np.dot(
                    embeddings[i],
                    embeddings[j]
                )
            )

            candidates.append(
                (
                    j,
                    overlap,
                    similarity
                )
            )


        # ====================================================
        # POSITIVE PAIRS
        # ====================================================
        #
        # Strong tag relationship
        #
        # NOTE:
        # These are pseudo-labels, not real user labels.
        # ====================================================

        positives = [
            item
            for item in candidates
            if item[1] >= 0.25
        ]

        positives = sorted(
            positives,
            key=lambda x: x[1],
            reverse=True
        )

        positives = positives[
            :max_pairs_per_video
        ]

        for item in positives:

            j = item[0]

            positive_pairs.append(
                (i, j, 1)
            )


        # ====================================================
        # NEGATIVE PAIRS
        # ====================================================

        negatives = [
            item
            for item in candidates
            if item[1] == 0
        ]

        negatives = sorted(
            negatives,
            key=lambda x: x[2]
        )

        negatives = negatives[
            :max_pairs_per_video
        ]

        for item in negatives:

            j = item[0]

            negative_pairs.append(
                (i, j, 0)
            )


    positive_pairs = np.array(
        positive_pairs,
        dtype=np.int64
    )

    negative_pairs = np.array(
        negative_pairs,
        dtype=np.int64
    )

    return positive_pairs, negative_pairs


# ============================================================
# GENERATE TRAINING PAIRS
# ============================================================

print("\nCreating training pairs...")

train_positive, train_negative = generate_pairs(
    train_videos
)

print(
    f"Train positive : {len(train_positive)}"
)

print(
    f"Train negative : {len(train_negative)}"
)


# ============================================================
# GENERATE VALIDATION PAIRS
# ============================================================

print("\nCreating validation pairs...")

val_positive, val_negative = generate_pairs(
    val_videos
)

print(
    f"Validation positive : {len(val_positive)}"
)

print(
    f"Validation negative : {len(val_negative)}"
)


# ============================================================
# GENERATE TEST PAIRS
# ============================================================

print("\nCreating testing pairs...")

test_positive, test_negative = generate_pairs(
    test_videos
)

print(
    f"Test positive : {len(test_positive)}"
)

print(
    f"Test negative : {len(test_negative)}"
)


# ============================================================
# COMBINE
# ============================================================

train_pairs = np.vstack(
    [train_positive, train_negative]
)

val_pairs = np.vstack(
    [val_positive, val_negative]
)

test_pairs = np.vstack(
    [test_positive, test_negative]
)


# ============================================================
# SHUFFLE
# ============================================================

rng = np.random.default_rng(42)

rng.shuffle(train_pairs)
rng.shuffle(val_pairs)
rng.shuffle(test_pairs)


# ============================================================
# SAVE
# ============================================================

np.save(
    OUTPUT_DIR / "train_pairs.npy",
    train_pairs
)

np.save(
    OUTPUT_DIR / "val_pairs.npy",
    val_pairs
)

np.save(
    OUTPUT_DIR / "test_pairs.npy",
    test_pairs
)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("TRAINING DATA READY")
print("=" * 70)

print(
    f"Training pairs   : {len(train_pairs)}"
)

print(
    f"Validation pairs : {len(val_pairs)}"
)

print(
    f"Testing pairs    : {len(test_pairs)}"
)

print("\nSaved:")

print(
    OUTPUT_DIR / "train_pairs.npy"
)

print(
    OUTPUT_DIR / "val_pairs.npy"
)

print(
    OUTPUT_DIR / "test_pairs.npy"
)

print("\n" + "=" * 70)