# AfyaPlus AI Capstone — Week 5
## Multimodal Intake: Images & Voice → Safe Text Output

A self-contained capstone consolidating Week 5: CLIP image search with a documented
similarity threshold, vision captioning with safety guardrails, local Whisper
transcription with structured JSON extraction, a unified single-input router Gradio
app, and a before/after evaluation table with a stakeholder memo.

This application accepts **either an image or an audio file** and produces meaningful,
safe text output. Images are captioned; audio is transcribed and key fields are
extracted. All outputs are informational only — not a medical diagnosis.

### What's inside

| File | Purpose |
|------|---------|
| `llm.py` | DeepSeek (Token Harbor) / OpenRouter client |
| `clip_utils.py` | OpenCLIP image/text encoders (lazy-loaded) |
| `build_index.py` | Build `image_index.pkl` from `images/` |
| `search.py` | Text-to-image search; top_k=15, min_similarity=0.30 (documented) |
| `classify_image.py` | Zero-shot topic classification |
| `auto_tagger.py` | Auto-tag with a review threshold |
| `caption_image.py` | Safe, non-diagnostic caption (vision API) + disclaimer |
| `transcribe_audio.py` | Local Faster-Whisper transcription |
| `field_report.py` | Transcript → structured JSON extraction + refusal threshold |
| `router.py` | Dispatch image vs audio to the right pipeline |
| `app.py` | **Unified single-input router Gradio app** (image vs audio) |
| `images/` | 17 sample health-education images (for the CLIP index) |
| `make_sample_images.py` | Generates 6 additional topical poster images (to reach 15+) |
| `audio/` | Sample voice notes (for transcription) |
| `memo.md` | One-page stakeholder go/no-go memo |
| `evaluation_results.md` | Before/after evaluation table for all 3 capabilities |

### Setup

```bash
cd capstone-week5
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

### Run

```bash
# 1. Build the CLIP image index
python build_index.py

# 2. Test image search (top_k=15, min_similarity=0.30)
python search.py "a poster about mosquito nets"

# 3. Caption an image
python caption_image.py images/first_aid_kit.jpg

# 4. Transcribe audio + extract fields
python transcribe_audio.py audio/sample_report.mp3
python field_report.py audio

# 5. Launch the unified router app
python app.py   # Gradio at http://127.0.0.1:7860
```

### Provider & cost

- Captioning/chat use the vision API (GPT-4o / DeepSeek via Token Harbor) — paid, ~$0.15–0.50 per full run.
- CLIP retrieval and Whisper transcription run **locally** and cost nothing.
- If OpenAI credits run out, equivalent open-source models (BLIP-2, faster-whisper) may be used; architecture and safety behaviour are what's graded.

### Safety

- Captions and transcripts are **informational only, not a medical diagnosis**.
- Every safety-sensitive caption ends with the mandatory disclaimer.
- The router applies an **UNREADABLE** refusal threshold for garbled/empty audio.
- Structured extraction pulls only key domain fields; no diagnosis is inferred.