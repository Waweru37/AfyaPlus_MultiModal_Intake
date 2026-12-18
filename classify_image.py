# classify_image.py - zero-shot topic classification of an image with CLIP.
import os
import sys
from clip_utils import encode_image, encode_text, list_images

TOPICS = [
    "nutrition and healthy food",
    "malaria prevention",
    "hygiene and sanitation",
    "maternal and antenatal care",
    "first aid",
    "diabetes management",
]


def classify(path: str):
    img_vec = encode_image(path)
    sims = {topic: float(img_vec @ encode_text(topic)) for topic in TOPICS}
    ranked = sorted(sims.items(), key=lambda x: -x[1])
    total = sum(max(0.0, s) for _, s in ranked) or 1.0
    return [(t, round(max(0.0, s) / total * 100, 2)) for t, s in ranked]


if __name__ == "__main__":
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        imgs = list_images("images")
        if not imgs:
            print("No images found. Provide a path: python classify_image.py <image>")
            raise SystemExit(0)
        path = imgs[0]
    try:
        print(f"Image: {path}\n")
        for topic, pct in classify(path):
            print(f"  {pct:5.2f}%  {topic}")
    except RuntimeError as e:
        print(f"[skip] {e}")
