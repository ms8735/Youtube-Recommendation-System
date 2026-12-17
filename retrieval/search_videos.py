import numpy as np
import pandas as pd
import faiss

from pathlib import Path
from sentence_transformers import SentenceTransformer


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = BASE_DIR / "data" / "processed" / "videos_clean.csv"

EMBEDDINGS_FILE = (
    BASE_DIR / "embeddings" / "video_embeddings.npy"
)

VIDEO_IDS_FILE = (
    BASE_DIR / "embeddings" / "video_ids.npy"
)

INDEX_FILE = (
    BASE_DIR / "retrieval" / "video_index.faiss"
)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("SEMANTIC VIDEO SEARCH")
print("=" * 70)

df = pd.read_csv(DATA_FILE)

embeddings = np.load(EMBEDDINGS_FILE)

video_ids = np.load(
    VIDEO_IDS_FILE,
    allow_pickle=True
)


# ============================================================
# LOAD FAISS
# ============================================================

index = faiss.read_index(
    str(INDEX_FILE)
)

print(f"\nVideos loaded      : {len(df)}")
print(f"Embeddings loaded  : {len(embeddings)}")
print(f"FAISS vectors      : {index.ntotal}")


# ============================================================
# LOAD SENTENCE TRANSFORMER
# ============================================================

print("\nLoading Sentence Transformer...")

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("Model loaded.")


# ============================================================
# SEARCH FUNCTION
# ============================================================

def search_videos(query, top_k=10):

    # Convert query into embedding
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = query_embedding.astype(
        "float32"
    )

    # Search FAISS
    scores, indices = index.search(
        query_embedding,
        top_k
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        video_id = str(video_ids[idx])

        # Find corresponding video
        video = df[
            df["Video_ID"].astype(str) == video_id
        ]

        if len(video) == 0:
            continue

        video = video.iloc[0]

        results.append({
            "Video_ID": video_id,
            "Title": video["Title"],
            "Channel": video["Channel_Name"],
            "Category_ID": video["Category_ID"],
            "Views": video["Views"],
            "Likes": video["Likes"],
            "Comments": video["Comments"],
            "Similarity": float(score)
        })

    return pd.DataFrame(results)


# ============================================================
# INTERACTIVE SEARCH
# ============================================================

while True:

    print("\n" + "-" * 70)

    query = input(
        "\nEnter your search query "
        "(type 'exit' to stop): "
    )

    if query.lower().strip() == "exit":
        print("\nSearch ended.")
        break

    if not query.strip():
        print("Please enter a query.")
        continue

    results = search_videos(
        query,
        top_k=10
    )

    print("\n" + "=" * 70)
    print(f"TOP RESULTS FOR: {query}")
    print("=" * 70)

    if len(results) == 0:
        print("No results found.")
        continue

    for i, row in results.iterrows():

        print(f"\n{i + 1}. {row['Title']}")
        print(f"   Channel    : {row['Channel']}")
        print(f"   Category   : {row['Category_ID']}")
        print(f"   Views      : {int(row['Views']):,}")
        print(f"   Likes      : {int(row['Likes']):,}")
        print(f"   Comments   : {int(row['Comments']):,}")
        print(f"   Similarity : {row['Similarity']:.4f}")

    print("=" * 70)