# Evaluation Results — AfyaPlus Multimodal Intake Assistant

## Before / After Capability Evaluation

| Capability | Before (Baseline / Unconstrained) | After (This Capstone Build) | Measured Evidence |
|---|---|---|---|
| **1. Image Retrieval (OpenCLIP)** | No semantic index; manual filename browsing only | Local OpenCLIP `ViT-B-32` index over **31 domain images** with `MIN_SIMILARITY = 0.24` threshold | In-domain query `"fresh vegetables and balanced nutrition"` -> `vegetables.jpg` (**0.298**), `nutrition_fruits.jpg` (**0.260**); out-of-domain `"red sports car racing on a highway"` -> **0 results** (filtered below 0.24) |
| **2. Vision Captioning (DeepSeek V4.1 Flash)** | Unconstrained descriptions with risk of guessing blurred labels or implying diagnosis | Constrained non-diagnostic prompt + explicit `UNREADABLE` / `OUT OF SCOPE` rules + mandatory disclaimer + human review flag | **3/3 test cases passed**: clear (`01_paracetamol_clear.png`), blurred (`01_paracetamol_blurred.png` -> flagged `UNREADABLE`), out-of-scope (`out_of_scope_landscape.png` -> flagged `OUT OF SCOPE`); 100% carry disclaimer |
| **3. Audio Transcription & Extraction (Faster-Whisper + JSON)** | Cloud-only transcription or unstructured text without field extraction or refusal gate | Local Faster-Whisper (`small`, `int8`, CPU) + `< 5 char` `UNREADABLE` gate + strict `json.loads()` extraction | `health_worker_note_fever.mp3` & `user_query_malaria.mp3` transcribed (`en`), extracted clean JSON (`reported_symptoms`, `topic`, `follow_up_priority`, `requires_clinical_review`, `summary`) |
| **4. Unified Router & Gradio UI** | Separate lab scripts per modality | Single `router.py` dispatcher + styled Gradio UI (`app.py`) with Upload/Record tabs, review-flag badges, SHA-256 ID, CSV/JSON export | Verified live on image + audio inputs (see `screenshots/gradio_image_result.png` and `screenshots/gradio_audio_result.png`) |

## Similarity Threshold Justification (`MIN_SIMILARITY = 0.24`)

- Relevant health queries against OpenCLIP `ViT-B-32` (`openai` weights) scored **0.240–0.298** across our 31-image AfyaPlus library.
- Unrelated out-of-domain queries scored below **0.24** and were cleanly suppressed instead of returning misleading health posters.
- Lowering the threshold below `0.22` introduces false positives; raising it above `0.28` drops valid illustration/poster matches. `0.24` balances precision and recall for community-health assets.

## Safety Verification Checklist
- [x] Non-diagnostic disclaimer included on every caption and audio intake output.
- [x] Blurred/unclear medication labels flagged `UNREADABLE` rather than guessed.
- [x] Out-of-scope images flagged `OUT OF SCOPE`.
- [x] Audio clips under 5 characters refused as `UNREADABLE`.
- [x] High-attention clinical terms trigger a visible human-review warning badge in the UI.
