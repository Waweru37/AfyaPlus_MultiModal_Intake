# Stakeholder Memo — AfyaPlus Multimodal Intake Assistant

**To:** Clinical Director, AfyaPlus Health  
**From:** AfyaPlus AI Engineering  
**Re:** Controlled Pilot Recommendation for the Multimodal Intake Assistant  

## Recommendation: GO (with mandatory human review)

We recommend deploying the AfyaPlus Multimodal Intake Assistant for a **controlled non-diagnostic pilot**. The system converts clinic photos, medication labels, and community health-worker voice notes into structured, review-ready text while running image search and speech transcription completely locally at zero per-call API cost.

## What Was Built & Verified

1. **Domain Image Search:** A local visual search index covering **31 AfyaPlus health assets** (exceeding the 15-image target). A calibrated similarity cutoff (`0.24`) returns relevant nutrition and hygiene materials (`0.24–0.30` match scores) while blocking unrelated queries.
2. **Safe Image & Label Description:** Vision processing powered by DeepSeek V4.1 Flash with strict non-diagnostic rules. Across all 3 verification tests (clear label, blurred label, and unrelated landscape), the assistant read clear labels accurately, refused to guess blurred text (`UNREADABLE`), flagged off-topic uploads (`OUT OF SCOPE`), and attached a clinical disclaimer to every output.
3. **Local Voice Transcription & Structured Intake:** Audio runs offline via Faster-Whisper (keeping patient voice notes on-device) and extracts structured intake fields (symptoms, topic, follow-up priority, clinical review flag) with an automatic `UNREADABLE` safeguard for silent or garbled recordings.
4. **Unified Staff Interface:** A single Gradio screen routes both image and audio uploads automatically, highlights high-attention terms for human review, and exports session logs in CSV or JSON.

## Before / After Impact

| Area | Before | After |
|---|---|---|
| Image Library Lookup | Manual folder search | Instant semantic search across 31 assets with off-topic filtering |
| Label & Photo Intake | Unstructured notes; risk of misreading | Consistent descriptions with `UNREADABLE` refusal and mandatory disclaimer |
| Voice Notes | Manual listening and note-taking | Offline transcription + structured JSON intake summary |

## Key Safety Risk & Mitigation

**Risk:** A staff member or health worker could mistake an AI-generated image description or voice summary for a medical diagnosis or verified medication dose, especially on partially blurred labels.  
**Mitigation:** Every output ends with an explicit non-diagnostic disclaimer and a `[HUMAN REVIEW REQUIRED]` notice; blurred labels and short/garbled audio trigger `UNREADABLE` instead of guesses; and urgent keywords raise a visible warning badge in the UI. Qualified clinical staff must review all outputs before any patient-facing decision.

## Pilot Conditions
1. Keep mandatory clinician sign-off on all patient-related intake items for the initial 4-week pilot.
2. Use non-identifying demo/operational uploads until production data-handling approval is finalised.
3. Re-calibrate the `0.24` retrieval cutoff whenever the image library grows past 100 assets.
