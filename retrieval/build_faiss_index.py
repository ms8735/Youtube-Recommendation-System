import numpy as np
import faiss
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

EMBEDDINGS_FILE = BASE_DIR / "embeddings" / "video_embeddings.npy"
VIDEO_IDS_FILE = BASE_DIR / "embeddings" / "video_ids.npy"

OUTPUT_DIR = BASE_DIR / "retrieval"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

INDEX_FILE = OUTPUT_DIR / "video_index.faiss"


# ============================================================
# LOAD EMBEDDINGS
# ============================================================

print("=" * 60)
print("STEP 3 - BUILDING FAISS INDEX")
print("=" * 60)

print("\nLoading embeddings...")

embeddings = np.load(EMBEDDINGS_FILE)

video_ids = np.load(
    VIDEO_IDS_FILE,
    allow_pickle=True
)

print(f"Embeddings shape : {embeddings.shape}")
print(f"Video IDs        : {len(video_ids)}")


# ============================================================
# VALIDATION
# ============================================================

if len(embeddings) != len(video_ids):
    raise ValueError(
        "Number of embeddings and Video IDs do not match."
    )


if embeddings.dtype != np.float32:
    embeddings = embeddings.astype("float32")


# ============================================================
# CREATE FAISS INDEX
# ============================================================

dimension = embeddings.shape[1]

print(f"\nEmbedding dimension: {dimension}")

# Because embeddings were normalized,
# Inner Product is equivalent to cosine similarity.

index = faiss.IndexFlatIP(dimension)

index.add(embeddings)


# ============================================================
# SAVE INDEX
# ============================================================

faiss.write_index(index, str(INDEX_FILE))


# ============================================================
# VALIDATION
# ============================================================

print("\n" + "=" * 60)
print("FAISS INDEX CREATED")
print("=" * 60)

print(f"Number of vectors : {index.ntotal}")
print(f"Vector dimension  : {index.d}")
print(f"Index type        : IndexFlatIP")

print("\nSaved:")
print(INDEX_FILE)

print("\n" + "=" * 60)