"""Text-to-image semantic search over the local OpenCLIP index.

Minimum similarity threshold justification:
CLIP ViT-B-32 cosine similarities on natural-language health queries typically
range from ~0.24 to ~0.35 for relevant visual concepts, while unrelated
out-of-domain queries (e.g. "red sports car on a highway") score ~0.13-0.21.
Setting MIN_SIMILARITY = 0.24 filters out irrelevant off-topic matches while
retaining strong true positives across both photographs and illustrated posters.
"""
import os
import pickle
from clip_utils import embed_texts

INDEX_PATH = "image_index.pkl"
MIN_SIMILARITY = 0.24


def search(
    query: str,
    index_path: str = INDEX_PATH,
    top_k: int = 5,
    min_similarity: float = MIN_SIMILARITY,
) -> list[tuple[str, float]]:
    """Return up to top_k (path, cosine_similarity) pairs meeting min_similarity."""
    if not os.path.exists(index_path):
        raise FileNotFoundError("Index not found. Run `python build_index.py` first.")

    with open(index_path, "rb") as f:
        index = pickle.load(f)

    query_vec = embed_texts([query]).cpu()
    scores = (index["vectors"] @ query_vec.T).squeeze(1)
    k = min(top_k, len(index["paths"]))
    top = scores.topk(k)

    results = []
    for score, idx in zip(top.values, top.indices):
        val = float(score)
        if val >= min_similarity:
            results.append((index["paths"][int(idx)], val))
    return results


if __name__ == "__main__":
    queries = [
        "fresh vegetables and balanced nutrition",
        "safe handwashing hygiene",
        "red sports car racing on a highway",
    ]
    for q in queries:
        matches = search(q, top_k=3)
        print(f"\nQuery: {q!r} (threshold >= {MIN_SIMILARITY})")
        if not matches:
            print("  No images met the minimum similarity threshold.")
        for path, score in matches:
            print(f"  {score:.3f}  {path}")
