# ingest.py - turn any uploaded file or folder into searchable text in knowledge.json.
# This is how the app handles real inputs: point it at a file or a folder, and every
# image is captioned and every audio file is transcribed, then appended as a record.
# Usage: python ingest.py <file-or-folder>
import os
import sys
import json

KNOWLEDGE = "knowledge.json"
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp")
AUDIO_EXT = (".mp3", ".wav", ".m4a", ".ogg")


def _load() -> list:
    if os.path.exists(KNOWLEDGE):
        try:
            with open(KNOWLEDGE, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def _save(records: list) -> None:
    with open(KNOWLEDGE, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)


def _kind(name: str) -> str:
    ext = os.path.splitext(name)[1].lower()
    if ext in IMAGE_EXT:
        return "image"
    if ext in AUDIO_EXT:
        return "audio"
    return "unsupported"


def ingest_one(path: str):
    """Route + convert one file to text and store it. Returns (text, added_bool)."""
    from router import process_input

    if not os.path.isfile(path) or _kind(path) == "unsupported":
        return f"Unsupported or missing file: {path}", False

    text = process_input(path)
    records = _load()
    if path in {r.get("source") for r in records}:
        return text, False
    records.append({"source": path, "type": _kind(path), "text": text})
    _save(records)
    return text, True


def ingest_path(path: str) -> int:
    if os.path.isfile(path):
        files = [path]
    elif os.path.isdir(path):
        files = [os.path.join(path, n) for n in sorted(os.listdir(path))]
    else:
        print(f"Path not found: {path}")
        return 0

    added = 0
    for f in files:
        if not os.path.isfile(f) or _kind(f) == "unsupported":
            continue
        text, was_added = ingest_one(f)
        print(f"  {'ingested' if was_added else 'skipped (already present)'}: {f}")
        added += int(was_added)

    print(f"Added {added} record(s). knowledge.json now holds {len(_load())}.")
    return added


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ingest.py <file-or-folder>")
        raise SystemExit(0)
    ingest_path(sys.argv[1])