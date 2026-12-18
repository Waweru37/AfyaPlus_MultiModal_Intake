"""Unified input router dispatching uploaded images vs audio files."""
import json
import os
from caption_image import caption_image
from transcribe_audio import transcribe_and_extract

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".webm", ".aac"}


def process_input(file_path: str) -> str:
    """Route an image to safe vision captioning or audio to local Whisper + JSON extraction."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext in IMAGE_EXTENSIONS:
        return "[Image Caption]\n\n" + caption_image(file_path)

    if ext in AUDIO_EXTENSIONS:
        result = transcribe_and_extract(file_path)
        extracted_pretty = json.dumps(result["extracted"], indent=2, ensure_ascii=False)
        return (
            f"[Audio Transcript - detected language: {result['language']}]\n"
            f"{result['transcript']}\n\n"
            f"[Structured Intake JSON]\n{extracted_pretty}\n\n"
            f"{result['disclaimer']}"
        )

    return f"Unsupported file type: {ext}. Upload an image (.jpg/.png) or audio (.mp3/.wav)."
