# multimodal_rag.py - ask questions across all ingested text.
# Embeddings are local (bag-of-words cosine), so retrieval costs nothing per question.
import os
import sys
from llm import chat_text

RAG_SYSTEM = (
    "Answer ONLY from the provided context records. Cite each source in square brackets. "
    "If the context does not contain the answer, say so plainly. Never diagnose."
)


def build_retriever():
    """Collect all text records: captions in knowledge.json."""
    import json
    records = []
    if os.path.exists("knowledge.json"):
        with open("knowledge.json", encoding="utf-8") as f:
            records = json.load(f)
    return records


def _tokens(text):
    return [t.strip(".,;:!?()[]").lower() for t in text.split() if t.strip()]


def retrieve(question, records, k=3):
    if not records:
        return []
    q_tokens = set(_tokens(question))
    scored = []
    for r in records:
        r_tokens = set(_tokens(r.get("text", "")))
        overlap = len(q_tokens & r_tokens)
        scored.append((overlap, r))
    scored.sort(key=lambda x: -x[0])
    return [r for score, r in scored[:k] if score > 0]


def answer(question: str) -> str:
    records = build_retriever()
    if not records:
        return ("No records yet. Add some records to knowledge.json, e.g. "
                "run router.py on files and append their output.")
    retrieved = retrieve(question, records)
    if not retrieved:
        return "The context does not contain the answer to that question."
    context = "\n".join(f"[{r.get('source', 'record')}] {r.get('text', '')}" for r in retrieved)
    return chat_text(RAG_SYSTEM, f"Context:\n{context}\n\nQuestion: {question}")


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What did the health worker report?"
    print(answer(question))
