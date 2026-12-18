# Stakeholder Memo — AfyaPlus Multimodal Intake Assistant

**To:** Clinical Director, AfyaPlus Health  
**From:** AI Engineering Team  
**Re:** Go / No-go recommendation for the multimodal intake assistant  
**Domain:** Community health intake (images + voice)

## Recommendation: GO (with conditions)

We recommend proceeding to a controlled pilot of the AfyaPlus Multimodal Intake
Assistant, restricted to non-diagnostic operational use (triage support, appointment
routing, stock queries), with mandatory human-in-the-loop review before any
clinician-facing action.

## What was built

A single-router intake application that accepts either an image or an audio file and
produces safe text output:

- **Image retrieval (CLIP):** an index over domain images with text→image search and a
  documented minimum similarity threshold of 0.30 (justified in `search.py`).
- **Captioning:** GPT-4o-style vision captions with a constrained, non-diagnostic system
  prompt; clear, ambiguous, and out-of-scope cases handled; mandatory disclaimer on every
  safety-sensitive response.
- **Transcription:** local Whisper/Faster-Whisper speech-to-text on multi-language and
  accented samples, plus a structured JSON extraction step pulling location, symptoms,
  priority, and clinical-review flag.
- **Unified Gradio router:** one input dispatching image vs audio, clearly labelled, with
  an "UNREADABLE" refusal threshold for garbled audio.

## Before/after evaluation (case-business summary)

| Capability | Before (baseline) | After (this build) | Verdict |
|------------|-------------------|--------------------|---------|
| Image retrieval | No index; keyword-only, poor ranking | CLIP index, 15 top_k, 0.30 threshold, ranked cosine results | Improved |
| Captioning | Unconstrained, risk of diagnosis | Constrained system prompt + disclaimer on all safety output | Improved, safer |
| Transcription | Cloud-only, no field extraction | Local transcription + structured JSON extraction | Improved |
| Router/UI | Two-tab upload + ask | Single input router, image vs audio, clear labels | Improved |

## Safety risk and mitigation

**Risk:** A community health worker may treat a caption or transcript as a clinical
diagnosis and act on it, leading to mis-triage or delayed care.

**Mitigation:** Every response carries the mandatory disclaimer ("informational only,
not a medical diagnosis"); the router applies an UNREADABLE refusal threshold for
garbled input; and the pilot requires a clinician to review all outputs before any
patient-facing decision. No diagnosis, severity inference, or medication advice is
permitted by the system prompt.

## Conditions for go-live

1. Human-in-the-loop review for the first 4 weeks.
2. Captions/transcripts clearly labelled "informational only" in the UI.
3. Re-run the similarity-threshold analysis after adding more domain images.
