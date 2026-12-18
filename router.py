# router.py - one function that dispatches an uploaded file to the right pipeline.
import os

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg"}


def process_input(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    if ext in IMAGE_EXTENSIONS:
        try:
            from caption_image import caption_image
            return "[Image Caption]\n\n" + caption_image(file_path)
        except Exception as e:
            return f"[Image Caption unavailable] {type(e).__name__}: {e}"
    if ext in AUDIO_EXTENSIONS:
        try:
            from transcribe_audio import transcribe
            transcript = transcribe(file_path)
            return f"[Audio Transcript - detected language: {transcript.language}]\n\n{transcript.text}"
        except Exception as e:
            return f"[Audio Transcript unavailable] {type(e).__name__}: {e}"
    return f"Unsupported file type: {ext}. Upload an image (.jpg/.png) or audio (.mp3/.wav)."


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python router.py <file-path>")
        raise SystemExit(0)
    print(process_input(sys.argv[1]))
