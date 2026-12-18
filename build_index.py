# build_index.py - build image_index.pkl from any folder of images using CLIP.
# Usage: python build_index.py [folder]   (default: images/)
import os
import sys
import pickle
import numpy as np
from clip_utils import encode_image, list_images

INDEX_FILE = "image_index.pkl"


def main(folder: str = "images"):
    images = list_images(folder)
    if not images:
        print(f"No images found in '{folder}/'. Add some .jpg/.png files or pass a folder.")
        return

    try:
        vectors = []
        for path in images:
            print(f"  encoding {path}")
            vectors.append(encode_image(path))
    except RuntimeError as e:
        print(f"[skip] {e}")
        return

    with open(INDEX_FILE, "wb") as f:
        pickle.dump({"paths": images, "vectors": np.array(vectors)}, f)
    print(f"Indexed {len(images)} images from '{folder}/' -> {INDEX_FILE}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "images")
