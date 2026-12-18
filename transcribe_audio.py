"""Local Faster-Whisper transcription + structured JSON field extraction.

Audio is transcribed locally using Faster-Whisper (no OpenAI Whisper API key
required). Transcripts shorter than MIN_TRANSCRIPT_CHARS are refused as
UNREADABLE. Valid transcripts pass through a JSON extraction step pulling
structured AfyaPlus intake fields.
"""
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from faster_whisper import WhisperModel
from shared.clients import get_text_client

MIN_TRANSCRIPT_CHARS = 5

DISCLAIMER = (
    "This transcript and extracted intake record are for informational purposes only "
    "and are not a medical diagnosis. Please consult an AfyaPlus clinician for assessment."
)

EXTRACTION_SYSTEM_PROMPT = (
    "You are the AfyaPlus audio intake extractor. Convert the voice transcript into a "
    "single strict JSON object with these exact keys:\n"
    '{"location": "string or null", "reported_symptoms": ["string"], '
    '"topic": "string", "follow_up_priority": "routine | urgent | review_required", '
    '"requires_clinical_review": true, "summary": "string"}\n'
    "Rules: Use ONLY facts explicitly stated in the transcript. Never invent symptoms, "
    "never diagnose a disease, and never recommend medication. Output valid JSON only."
)


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str


@dataclass
class Transcript:
    text: str
    language: str
    segments: list


@lru_cache(maxsize=2)
def load_model(model_size: str | None = None) -> WhisperModel:
    """Load and cache the Faster-Whisper ASR model."""
    size = model_size or os.getenv("WHISPER_MODEL_SIZE", "small")
    compute_type = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
    device = os.getenv("WHISPER_DEVICE", "cpu")
    return WhisperModel(size, device=device, compute_type=compute_type)


def transcribe_audio(audio_path: str, language: str | None = None) -> Transcript:
    """Transcribe audio locally and return text, detected language, and segments."""
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    model = load_model()
    segments_iter, info = model.transcribe(
        audio_path,
        language=language,
        vad_filter=True,
        beam_size=5,
    )
    segments = [TranscriptSegment(s.start, s.end, s.text) for s in segments_iter]
    text = " ".join(seg.text.strip() for seg in segments).strip()
    return Transcript(text=text, language=info.language or "unknown", segments=segments)


def extract_structured_fields(transcript_text: str, language: str = "unknown") -> dict:
    """Extract structured JSON intake fields from a transcript, enforcing UNREADABLE threshold."""
    cleaned = (transcript_text or "").strip()
    if len(cleaned) < MIN_TRANSCRIPT_CHARS:
        return {
            "status": "UNREADABLE",
            "location": None,
            "reported_symptoms": [],
            "topic": "unreadable_audio",
            "follow_up_priority": "review_required",
            "requires_clinical_review": True,
            "summary": "UNREADABLE: Audio transcript was empty or too short; human review required.",
        }

    client, model_name, _ = get_text_client()
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Detected language: {language}\nTranscript:\n{cleaned}",
            },
        ],
        response_format={"type": "json_object"},
        temperature=0.0,
        max_tokens=240,
    )
    raw = (response.choices[0].message.content or "").strip()
    data = json.loads(raw)
    data.setdefault("status", "OK")
    data.setdefault("requires_clinical_review", True)
    return data


def transcribe_and_extract(audio_path: str, language: str | None = None) -> dict:
    """Run local transcription followed by structured JSON field extraction."""
    transcript = transcribe_audio(audio_path, language=language)
    extracted = extract_structured_fields(transcript.text, language=transcript.language)
    return {
        "language": transcript.language,
        "transcript": transcript.text if len(transcript.text) >= MIN_TRANSCRIPT_CHARS else "UNREADABLE",
        "extracted": extracted,
        "disclaimer": DISCLAIMER,
    }


if __name__ == "__main__":
    samples = [
        os.path.join("audio", "health_worker_note_fever.mp3"),
        os.path.join("audio", "user_query_malaria.mp3"),
    ]
    for sample in samples:
        print("=" * 60)
        print(f"AUDIO: {sample}")
        out = transcribe_and_extract(sample)
        print("Detected language:", out["language"])
        print("Transcript:", out["transcript"])
        print("Extracted JSON:", json.dumps(out["extracted"], indent=2, ensure_ascii=False))
        print("Disclaimer:", out["disclaimer"])
