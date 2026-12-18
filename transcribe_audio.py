# transcribe_audio.py - local speech-to-text with Faster-Whisper.
import os
import sys


def transcribe(path: str):
    """Return an object with .text and .language. Raises RuntimeError if unavailable."""
    try:
        from faster_whisper import WhisperModel
    except Exception as e:
        raise RuntimeError(f"faster-whisper not installed ({type(e).__name__}).")
    size = os.getenv("WHISPER_MODEL_SIZE", "small")
    model = WhisperModel(size, device="cpu", compute_type="int8")
    segments, info = model.transcribe(path, beam_size=5, vad_filter=True)
    text = " ".join(seg.text.strip() for seg in segments)
    class Result:
        pass
    r = Result()
    r.text = text
    r.language = info.language
    return r


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python transcribe_audio.py <audio-path>")
        print("Tip: point at a file in ../afyaplus-ai-week5/Tuesday/audio/ for a demo.")
        raise SystemExit(0)
    path = sys.argv[1]
    if not os.path.exists(path):
        print(f"File not found: {path}")
        raise SystemExit(0)
    try:
        result = transcribe(path)
        print(f"[Audio Transcript - detected language: {result.language}]\n")
        print(result.text)
    except RuntimeError as e:
        print(f"[skip] {e}")
