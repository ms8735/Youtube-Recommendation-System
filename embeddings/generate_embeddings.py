import pandas as pd
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = BASE_DIR / "data" / "processed" / "videos_clean.csv"
OUTPUT_DIR = BASE_DIR / "embeddings"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EMBEDDINGS_FILE = OUTPUT_DIR / "video_embeddings.npy"
VIDEO_IDS_FILE = OUTPUT_DIR / "video_ids.npy"


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 60)
print("STEP 2 - SEMANTIC EMBEDDING GENERATION")
print("=" * 60)

print("\nLoading processed dataset...")

df = pd.read_csv(INPUT_FILE)

print(f"Videos loaded: {len(df)}")


# ============================================================
# CHECK REQUIRED COLUMN
# ============================================================

if "Combined_Text" not in df.columns:
    raise ValueError(
        "Combined_Text column not found in videos_clean.csv"
    )

if "Video_ID" not in df.columns:
    raise ValueError(
        "Video_ID column not found in videos_clean.csv"
    )


# ============================================================
# PREPARE TEXT
# ============================================================

texts = (
    df["Combined_Text"]
    .fillna("")
    .astype(str)
    .str.strip()
    .tolist()
)

video_ids = (
    df["Video_ID"]
    .astype(str)
    .to_numpy()
)


print(f"Text records: {len(texts)}")


# ============================================================
# LOAD SENTENCE TRANSFORMER
# ============================================================

print("\nLoading Sentence Transformer model...")

MODEL_NAME = "all-MiniLM-L6-v2"

model = SentenceTransformer(MODEL_NAME)

print(f"Model loaded: {MODEL_NAME}")


# ============================================================
# GENERATE EMBEDDINGS
# ============================================================

print("\nGenerating semantic embeddings...")
print("This may take some time during the first run.")

embeddings = model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)


# ============================================================
# VALIDATION
# ============================================================

print("\nEmbedding generation complete.")

print(f"Embedding shape: {embeddings.shape}")
print(f"Embedding dtype: {embeddings.dtype}")

if len(embeddings) != len(df):
    raise ValueError(
        "Number of embeddings does not match number of videos."
    )


# ============================================================
# SAVE EMBEDDINGS
# ============================================================

np.save(EMBEDDINGS_FILE, embeddings)
np.save(VIDEO_IDS_FILE, video_ids)


# ============================================================
# FINAL INFORMATION
# ============================================================

print("\n" + "=" * 60)
print("EMBEDDING GENERATION COMPLETE")
print("=" * 60)

print(f"Number of videos : {len(df)}")
print(f"Embedding shape  : {embeddings.shape}")
print(f"Embedding size   : {embeddings.shape[1]} dimensions")

print("\nSaved files:")
print(EMBEDDINGS_FILE)
print(VIDEO_IDS_FILE)

print("\nFirst embedding:")
print(embeddings[0][:10])

print("\n" + "=" * 60)