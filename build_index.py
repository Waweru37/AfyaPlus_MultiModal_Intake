"""Build the local OpenCLIP vector index over all domain images in images/."""
import os
import pickle
import torch
from clip_utils import embed_image

IMAGE_DIR = "images"
INDEX_PATH = "image_index.pkl"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


def build_index(image_dir: str = IMAGE_DIR, index_path: str = INDEX_PATH) -> int:
    """Encode every image in image_dir and save normalised CLIP vectors to index_path."""
    if not os.path.isdir(image_dir):
        raise SystemExit(f"Directory '{image_dir}/' not found.")

    paths, vectors = [], []
    for name in sorted(os.listdir(image_dir)):
        if not name.lower().endswith(IMAGE_EXTENSIONS):
            continue
        path = os.path.join(image_dir, name)
        try:
            vectors.append(embed_image(path).cpu())
            paths.append(path)
            print(f"Indexed: {path}")
        except Exception as exc:
            print(f"Skipped {path}: {exc}")

    if not vectors:
        raise SystemExit(f"No readable images found in '{image_dir}/'.")

    with open(index_path, "wb") as f:
        pickle.dump({"paths": paths, "vectors": torch.cat(vectors, dim=0)}, f)

    print(f"\nSaved {len(paths)} image vectors to {index_path}")
    return len(paths)


if __name__ == "__main__":
    build_index()
