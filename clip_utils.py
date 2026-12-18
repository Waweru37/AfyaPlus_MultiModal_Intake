"""OpenCLIP shared image/text embedding helpers (local, zero API cost)."""
import torch
import open_clip
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "ViT-B-32"
PRETRAINED = "openai"

MODEL, _, PREPROCESS = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
TOKENIZER = open_clip.get_tokenizer(MODEL_NAME)
MODEL = MODEL.to(DEVICE).eval()


@torch.no_grad()
def embed_image(image_path: str) -> torch.Tensor:
    """Return an L2-normalised image embedding tensor of shape (1, D)."""
    image = Image.open(image_path).convert("RGB")
    tensor = PREPROCESS(image).unsqueeze(0).to(DEVICE)
    vector = MODEL.encode_image(tensor)
    return vector / vector.norm(dim=-1, keepdim=True)


@torch.no_grad()
def embed_texts(texts: list[str]) -> torch.Tensor:
    """Return L2-normalised text embeddings of shape (N, D)."""
    tokens = TOKENIZER(texts).to(DEVICE)
    vectors = MODEL.encode_text(tokens)
    return vectors / vectors.norm(dim=-1, keepdim=True)
