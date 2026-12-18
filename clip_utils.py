# clip_utils.py - OpenCLIP image and text encoders (lazy-loaded).
import os

_model = None
_preprocess = None
_tokenizer = None

CLIP_MODEL = "ViT-B-32"
CLIP_PRETRAINED = "openai"


def load_clip():
    """Load OpenCLIP once. Returns (model, preprocess, tokenizer).
    Raises RuntimeError with a clear message if the weights cannot be loaded."""
    global _model, _preprocess, _tokenizer
    if _model is not None:
        return _model, _preprocess, _tokenizer
    try:
        import open_clip
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _, preprocess = open_clip.create_model_and_transforms(
            CLIP_MODEL, pretrained=CLIP_PRETRAINED
        )
        model = model.to(device).eval()
        tokenizer = open_clip.get_tokenizer(CLIP_MODEL)
        _model, _preprocess, _tokenizer = model, preprocess, tokenizer
        return model, preprocess, tokenizer
    except Exception as e:
        raise RuntimeError(
            f"Could not load OpenCLIP ({type(e).__name__}: {e}). "
            "First run downloads ~350 MB of weights; ensure internet access."
        )


def encode_image(path: str):
    import torch
    from PIL import Image
    model, preprocess, _ = load_clip()
    img = preprocess(Image.open(path).convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        feat = model.encode_image(img)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat.cpu().numpy()[0]


def encode_text(text: str):
    import torch
    model, _, tokenizer = load_clip()
    tokens = tokenizer([text])
    with torch.no_grad():
        feat = model.encode_text(tokens)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat.cpu().numpy()[0]


def list_images(folder: str = "images"):
    if not os.path.isdir(folder):
        return []
    return sorted(
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
    )
