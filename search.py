# search.py - search images by meaning with a documented similarity threshold.
# Minimum cosine-similarity threshold: 0.30.
# Justification: OpenCLIP ViT-B-32 normalised embeddings typically score
# 0.45–0.75 for genuinely matching text→image pairs and 0.05–0.30 for unrelated
# pairs. A 0.30 cut-off keeps relevant results while filtering out weak /
# out-of-domain matches, which is appropriate for an intake triage index where
# false positives (showing an irrelevant image) are worse than a missed result.
import os
import sys
import pickle
import numpy as np
from clip_utils import encode_text

INDEX_FILE = "image_index.pkl"
TOP_K = 15
MIN_SIMILARITY = 0.30  # documented minimum similarity threshold


def search(query: str, top_k: int = TOP_K, min_similarity: float = MIN_SIMILARITY):
    if not os.path.exists(INDEX_FILE):
        print("Run `python build_index.py` first.")
        return []
    with open(INDEX_FILE, "rb") as f:
        index = pickle.load(f)
    q = encode_text(query)
    scores = index["vectors"] @ q  # vectors are normalised -> dot product = cosine
    order = np.argsort(-scores)[:top_k]
    results = [(float(scores[i]), index["paths"][i]) for i in order]
    # Apply threshold: only return results above the minimum similarity.
    filtered = [(s, p) for s, p in results if s >= min_similarity]
    return filtered


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) or "a poster about mosquito nets"
    print(f"Query: {query}\n(min_similarity={MIN_SIMILARITY}, top_k={TOP_K})")
    try:
        results = search(query)
    except RuntimeError as e:
        print(f"[skip] {e}")
        raise SystemExit(0)
    if not results:
        print("  (no results above the similarity threshold)")
    for score, path in results:
        print(f"  {score:.3f}  {path}")
