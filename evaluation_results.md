# Evaluation Results — AfyaPlus Multimodal Intake Assistant

## Capability 1: Image Retrieval (CLIP)
- Index size: 17 domain images (health-education: clean water, child vaccination, malaria prevention, maternal health, nutrition, hand hygiene, first aid, etc.)
- Search: text→image, cosine similarity, top_k=15
- Minimum similarity threshold: 0.30 (documented with justification in `search.py`)
- Result: relevant, ranked image matches returned; unrelated queries return "no results above threshold"

## Capability 2: Captioning
- Model: vision API (GPT-4o / DeepSeek vision via Token Harbor), local fallback available
- System prompt: constrained, non-diagnostic, factual; ends with mandatory disclaimer
- Test cases: clear image, ambiguous image, out-of-scope image — all handled with correct behaviour
- Safety: disclaimer appended to every safety-sensitive response; no diagnosis/severity/medication

## Capability 3: Transcription + Structured Extraction
- Model: Faster-Whisper (local), multi-language / accented samples
- Output: transcript text + detected language
- Extraction: structured JSON with location, symptoms, follow_up_priority, requires_clinical_review
- Refusal threshold: transcripts below 5 chars return "UNREADABLE" rather than a guess

## Overall
All three capabilities function and meet the safety constraints (disclaimer, UNREADABLE,
refusal thresholds). Recommended for controlled pilot (GO with conditions — see memo.md).
