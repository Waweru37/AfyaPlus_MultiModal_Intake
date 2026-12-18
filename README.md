# AfyaPlus Multimodal Intake Assistant

## Overview

The AfyaPlus Multimodal Intake Assistant is a safety-constrained multimodal pipeline for community health intake. It accepts either an **image** (clinic photo, health poster, or medication label) or an **audio file** (community health-worker voice note or patient question) through a single router and Gradio interface, producing structured, non-diagnostic text outputs with mandatory human-review safeguards.

### Model & Provider Path
- **Image Retrieval (Local):** OpenCLIP `ViT-B-32` (`openai` weights) running locally at zero API cost.
- **Image Captioning (Cloud Vision):** **DeepSeek V4.1 Flash** (`deepseek-v4.1-flash:free`) via Token Harbor (replacing OpenAI GPT-4o Vision).
- **Audio Transcription (Local):** **Faster-Whisper** (`small`, `int8`, CPU) running completely offline (replacing OpenAI Whisper API).
- **Structured JSON Field Extraction (Cloud Text):** **DeepSeek V4.1 Flash** via Token Harbor with **NVIDIA Nemotron** (`nvidia/nemotron-3-ultra-550b-a55b:free`) via OpenRouter as fallback.
- **Multimodal RAG Extension (Local + Cloud):** Local `sentence-transformers/all-MiniLM-L6-v2` embeddings + DeepSeek/Nemotron grounded QA.

## Project Structure

- `images/`: 31 domain health-education and medication-label images used for the CLIP retrieval index and captioning tests.
- `audio/`: 7 community health audio samples (`.mp3`) for transcription and structured JSON extraction.
- `test_samples/`: Out-of-scope test image (`out_of_scope_landscape.png`) kept separate from the domain retrieval index.
- `screenshots/`: Live Gradio UI screenshots showing image (`gradio_image_result.png`) and audio (`gradio_audio_result.png`) results.
- `shared/`: API client configuration (`clients.py`) and image base64 helpers (`images.py`).
- `clip_utils.py`: OpenCLIP embedding utilities.
- `build_index.py`: Builds the OpenCLIP vector index (`image_index.pkl`) over `images/`.
- `search.py`: Text-to-image semantic search with `MIN_SIMILARITY = 0.24` threshold and justification.
- `caption_image.py`: Constrained DeepSeek vision captioner handling clear, ambiguous/blurred (`UNREADABLE`), and out-of-scope images.
- `transcribe_audio.py`: Local Faster-Whisper transcription + `UNREADABLE` threshold + JSON intake extraction.
- `router.py`: Single-entry input router dispatching image vs audio files.
- `app.py`: Unified Gradio web interface with Upload & Record tabs, attention-term review badges, SHA-256 IDs, and CSV/JSON export.
- `multimodal_rag.py`: Local Sentence Transformers + cloud LLM RAG module.
- `evaluation_results.md`: Before/after capability evaluation and threshold analysis.
- `memo.md`: One-page non-technical stakeholder memo with GO/NO-GO recommendation.

## How to Reproduce

1. **Environment setup:**
   ```bash
   python -m venv venv
   venv\Scripts\activate        # Windows PowerShell: .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   copy .env.example .env       # Add your TOKENHARBOR_API_KEY (and optional OPENROUTER_API_KEY)
   ```

2. **Build the CLIP image index (31 images):**
   ```bash
   python build_index.py
   python search.py
   ```

3. **Run individual capability checks:**
   ```bash
   python caption_image.py      # Tests clear, blurred (UNREADABLE), and out-of-scope images
   python transcribe_audio.py   # Transcribes audio locally and extracts structured intake JSON
   ```

4. **Launch the unified Gradio app:**
   ```bash
   python app.py
   ```
   Open the printed local URL (default `http://127.0.0.1:7860`).

## Screenshots

### Image Intake Result (`images/01_paracetamol_clear.png`)
![Gradio Image Result](screenshots/gradio_image_result.png)

### Audio Intake Result (`audio/health_worker_note_fever.mp3`)
![Gradio Audio Result](screenshots/gradio_audio_result.png)

## Safety Note
- Image captions, OCR readings, and audio transcripts are for **informational and operational purposes only** and are **not a medical diagnosis**.
- Blurred or illegible labels and empty/garbled recordings return `UNREADABLE` rather than guessing, and all safety-sensitive outputs require review by a qualified clinician.
