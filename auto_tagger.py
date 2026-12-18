# auto_tagger.py - zero-shot auto-tagging with a review threshold (no silent guessing).
import sys
from classify_image import classify, TOPICS
from clip_utils import list_images

REVIEW_THRESHOLD = 0.50  # below this, the image is flagged NEEDS_REVIEW


def tag(path: str):
    ranked = classify(path)
    top_topic, top_pct = ranked[0]
    if (top_pct / 100.0) < REVIEW_THRESHOLD:
        return ("NEEDS_REVIEW", round(top_pct / 100.0, 4))
    return (top_topic, round(top_pct / 100.0, 4))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        paths = sys.argv[1:]
    else:
        paths = list_images("images")
    if not paths:
        print("No images found. Provide a path or add images to images/.")
        raise SystemExit(0)
    try:
        for p in paths:
            label, score = tag(p)
            print(f"  {p}: {label} ({score})")
    except RuntimeError as e:
        print(f"[skip] {e}")
