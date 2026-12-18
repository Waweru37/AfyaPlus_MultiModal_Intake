"""Multimodal RAG extension: local Sentence Transformers embeddings + DeepSeek/OpenRouter QA."""
import json
import os
import numpy as np
from sentence_transformers import SentenceTransformer
from shared.clients import get_text_client

KNOWLEDGE_PATH = "knowledge.json"
CACHE_PATH = "embedding_cache.npz"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def embed(texts: list[str]) -> np.ndarray:
    model = SentenceTransformer(EMBEDDING_MODEL)
    return np.asarray(model.encode(texts, normalize_embeddings=True))


def build_knowledge_base(records: list[dict]) -> None:
    with open(KNOWLEDGE_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    vectors = embed([r["text"] for r in records])
    np.savez(CACHE_PATH, doc_vectors=vectors, knowledge_mtime=os.path.getmtime(KNOWLEDGE_PATH))


def load_docs_and_vectors():
    if not os.path.exists(KNOWLEDGE_PATH):
        raise FileNotFoundError("knowledge.json not found. Build knowledge records first.")
    with open(KNOWLEDGE_PATH, encoding="utf-8") as f:
        docs = json.load(f)
    mtime = os.path.getmtime(KNOWLEDGE_PATH)
    if os.path.exists(CACHE_PATH):
        cache = np.load(CACHE_PATH)
        if float(cache["knowledge_mtime"]) == mtime:
            return docs, cache["doc_vectors"]
    vectors = embed([d["text"] for d in docs])
    np.savez(CACHE_PATH, doc_vectors=vectors, knowledge_mtime=mtime)
    return docs, vectors


def ask(question: str, top_k: int = 4) -> str:
    docs, doc_vectors = load_docs_and_vectors()
    query_vec = embed([question])[0]
    scores = doc_vectors @ query_vec
    top_indices = np.argsort(scores)[::-1][:top_k]
    context = "\n\n".join(f"[{docs[i]['source']}] {docs[i]['text']}" for i in top_indices)

    client, model_name, _ = get_text_client()
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer using ONLY the provided context. Cite the [source] of every fact. "
                    "If the context does not contain the answer, say so. Never diagnose."
                ),
            },
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
        temperature=0.2,
        max_tokens=300,
    )
    return response.choices[0].message.content
