# main.py - run the Week 5 capstone end-to-end on whatever files are present.
# Nothing is hardwired to a specific filename: it discovers images/audio dynamically,
# exactly like a real intake app would when new uploads arrive.
import os


def section(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def first_file(folder, exts):
    if not os.path.isdir(folder):
        return None
    for name in sorted(os.listdir(folder)):
        if name.lower().endswith(exts):
            return os.path.join(folder, name)
    return None


def main():
    section("1. Build the image index (CLIP) from images/")
    try:
        import build_index
        build_index.main("images")
    except Exception as e:
        print(f"[skip] {type(e).__name__}: {e}")

    section("2. Search images by meaning")
    try:
        from search import search
        if os.path.exists("image_index.pkl"):
            for score, path in search("a poster about mosquito nets"):
                print(f"  {score:.3f}  {path}")
        else:
            print("No image index yet.")
    except Exception as e:
        print(f"[skip] {type(e).__name__}: {e}")

    section("3. Transcribe the first available voice note (Faster-Whisper)")
    audio = first_file("audio", (".mp3", ".wav", ".m4a", ".ogg"))
    if audio:
        print(f"  using {audio}")
        try:
            from transcribe_audio import transcribe
            result = transcribe(audio)
            print(f"[detected language: {result.language}]")
            print(result.text)
        except Exception as e:
            print(f"[skip] {type(e).__name__}: {e}")
    else:
        print("No audio files found in audio/.")

    section("4. RAG over ingested text")
    from multimodal_rag import answer
    print(answer("What did the health worker report?"))

    section("Tip: ingest any real upload with  python ingest.py <file-or-folder>")
    section("Done.")


if __name__ == "__main__":
    main()
