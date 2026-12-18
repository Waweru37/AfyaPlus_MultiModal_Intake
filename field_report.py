# field_report.py - voice-note triage pipeline (Week 5 audio capstone).
# audio -> transcript (Faster-Whisper) -> structured JSON (LLM) -> deterministic routing -> CSV.
# The LLM extracts; deterministic rules decide what reaches a clinician.
import os
import csv
import json
from llm import build_client, chat_text

EXTRACT_PROMPT = (
    "From the transcript, return ONLY JSON with fields: location, symptoms (list), "
    "follow_up_priority (routine | supervisor_review | same_day_callback), "
    "requires_clinical_review (true/false). Base every field on the transcript only; "
    "do not infer a diagnosis."
)
TRIGGERS = ["children under five", "urgent follow-up", "not breathing"]
INBOX = "review_inbox.csv"


def transcribe_file(path: str):
    from transcribe_audio import transcribe
    return transcribe(path)


def extract_fields(transcript_text: str) -> dict:
    client, model = build_client()
    if client is None:
        return {"follow_up_priority": "routine", "requires_clinical_review": False,
                "routing_rationale": "offline (no model key)"}
    try:
        r = client.chat.completions.create(
            model=model, temperature=0,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": EXTRACT_PROMPT},
                      {"role": "user", "content": transcript_text}],
        )
        return json.loads(r.choices[0].message.content)
    except Exception:
        return {"follow_up_priority": "routine", "requires_clinical_review": False,
                "routing_rationale": "extraction unavailable"}


def apply_ops_routing(fields: dict) -> dict:
    text = " ".join(str(v) for v in fields.values()).lower()
    fired = [t for t in TRIGGERS if t in text]
    fields["requires_clinical_review"] = (
        bool(fired) or fields.get("follow_up_priority") != "routine"
    )
    fields["routing_rationale"] = ", ".join(fired) or "priority flag"
    return fields


def process_folder(folder: str = "audio"):
    if not os.path.isdir(folder):
        print(f"No '{folder}/' folder found.")
        return
    names = sorted(n for n in os.listdir(folder)
                   if n.lower().endswith((".mp3", ".wav", ".m4a")))
    if not names:
        print(f"No audio files in '{folder}/'.")
        return

    new = not os.path.exists(INBOX)
    with open(INBOX, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["source", "priority", "rationale"])
        for name in names:
            try:
                transcript = transcribe_file(os.path.join(folder, name))
                fields = apply_ops_routing(extract_fields(transcript.text))
            except Exception as e:
                print(f"  [skip] {name}: {type(e).__name__}")
                continue
            if fields.get("requires_clinical_review"):
                w.writerow([name, fields.get("follow_up_priority", "unknown"),
                            fields.get("routing_rationale", "")])
                print(f"  flagged: {name} -> {fields.get('follow_up_priority')}")

    if os.path.exists(INBOX):
        print(f"\n{INBOX}:")
        print(open(INBOX, encoding="utf-8").read())




def build_field_report(path: str) -> str:
    """Transcribe an audio file and return structured JSON of extracted fields."""
    try:
        from transcribe_audio import transcribe
        result = transcribe(path)
    except Exception:
        return json.dumps({"status": "UNREADABLE", "reason": "transcription unavailable"})

    text = getattr(result, "text", "") or ""
    if not text or not text.strip() or len(text.strip()) < 5:
        return json.dumps({"status": "UNREADABLE", "reason": "transcript below refusal threshold"})

    fields = extract_fields(text)
    fields = apply_ops_routing(fields)
    fields["language"] = getattr(result, "language", "unknown")
    fields["status"] = "OK"
    return json.dumps(fields, indent=2)

if __name__ == "__main__":
    import sys
    process_folder(sys.argv[1] if len(sys.argv) > 1 else "audio")