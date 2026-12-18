"""Unified Gradio interface for the AfyaPlus Multimodal Intake Assistant.

Accepts either an image or an audio recording/upload through a single input
router, shows clear non-technical labels, attention badges, session history,
and CSV/JSON log export.
"""
import csv
import hashlib
import html
import json
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path

import gradio as gr
from router import process_input

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm", ".aac"}
MAX_FILE_MB = 25

ATTENTION_TERMS = (
    "unconscious", "unresponsive", "seizure", "convulsion", "not breathing",
    "difficulty breathing", "chest pain", "severe bleeding", "heavy bleeding",
    "high fever", "poison", "snake bite", "unreadable", "out of scope",
)

HISTORY_HEADERS = ["Time", "File", "Type", "Size (KB)", "Seconds", "Review flag", "Status", "ID"]

THEME = gr.themes.Soft(
    primary_hue="teal",
    secondary_hue="emerald",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
)

CSS = """
.gradio-container {max-width: 1100px !important; margin: auto;}
#hero {
    background: linear-gradient(135deg, #0f766e 0%, #059669 100%);
    color: #fff; padding: 22px 26px; border-radius: 16px; margin-bottom: 14px;
}
#hero h1 {color: #fff; margin: 0 0 6px 0; font-size: 1.7rem;}
#hero p {color: #d1fae5; margin: 0; font-size: 0.95rem;}
.badge {display: inline-block; padding: 4px 12px; border-radius: 999px;
        font-size: 0.82rem; font-weight: 600; margin: 2px 6px 2px 0;}
.badge-ok {background: #d1fae5; color: #065f46;}
.badge-warn {background: #fef3c7; color: #92400e;}
.badge-err {background: #fee2e2; color: #991b1b;}
.badge-info {background: #e0f2fe; color: #075985;}
#disclaimer {border-left: 4px solid #f59e0b; background: #fffbeb; color: #78350f;
             padding: 10px 14px; border-radius: 8px; font-size: 0.88rem;}
#run-btn {font-weight: 600;}
"""

HERO_HTML = """
<div id="hero">
  <h1>AfyaPlus Multimodal Intake Assistant</h1>
  <p>Upload a clinic photo or health-worker voice note. Images are described safely
  by DeepSeek V4.1 Flash; audio is transcribed locally with Faster-Whisper and
  structured into intake fields.</p>
</div>
"""

DISCLAIMER_HTML = (
    '<div id="disclaimer"><b>Informational &amp; Operational Aid Only — Not a Diagnosis.</b> '
    "All outputs require human clinical review before any patient decision.</div>"
)


def detect_file_type(file_path: str) -> str:
    ext = Path(file_path).suffix.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in AUDIO_EXTS:
        return "audio"
    return "unsupported"


def file_size_kb(file_path: str) -> float:
    return round(os.path.getsize(file_path) / 1024, 1)


def short_hash(file_path: str, length: int = 8) -> str:
    digest = hashlib.sha256()
    with open(file_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:length]


def validate_file(file_path: str | None):
    if not file_path:
        return None, "Please upload or record an image or audio file first."
    if not os.path.exists(file_path):
        return None, "The uploaded file could not be found. Please try again."
    kind = detect_file_type(file_path)
    if kind == "unsupported":
        allowed = ", ".join(sorted(IMAGE_EXTS | AUDIO_EXTS))
        return None, f"Unsupported file type. Allowed: {allowed}"
    if file_size_kb(file_path) > MAX_FILE_MB * 1024:
        return None, f"File is larger than the {MAX_FILE_MB} MB limit."
    return kind, None


def find_attention_terms(text: str) -> list[str]:
    lowered = (text or "").lower()
    return [term for term in ATTENTION_TERMS if term in lowered]


def badge(text: str, style: str = "info") -> str:
    return f'<span class="badge badge-{style}">{html.escape(text)}</span>'


def build_status(kind: str, name: str, size_kb: float, seconds: float, flags=None, error=None) -> str:
    if error:
        return badge("Error", "err") + badge(error, "err")
    parts = [
        badge("Processed", "ok"),
        badge(kind.capitalize(), "info"),
        badge(f"{size_kb} KB", "info"),
        badge(f"{seconds:.1f}s", "info"),
    ]
    if flags:
        parts.append(badge("Human review flag: " + ", ".join(flags), "warn"))
    return "".join(parts)


def format_result(result: str, kind: str, name: str, file_id: str) -> str:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    header = (
        f"Source: {name} ({kind})   |   ID: {file_id}   |   {stamp}\n"
        + "-" * 60 + "\n"
    )
    return header + str(result).strip()


def history_rows(history: list[dict]) -> list[list]:
    return [[row[h] for h in HISTORY_HEADERS] for row in history]


def handle_upload(file_path, history=None):
    history = list(history or [])
    kind, error = validate_file(file_path)
    if error:
        return error, build_status("", "", 0, 0, error=error), None, history_rows(history), history

    name = Path(file_path).name
    size_kb = file_size_kb(file_path)
    file_id = short_hash(file_path)
    start = time.perf_counter()

    try:
        raw = process_input(file_path)
    except Exception as exc:
        seconds = time.perf_counter() - start
        message = f"Could not process this file: {exc}"
        history.append({
            "Time": datetime.now().strftime("%H:%M:%S"),
            "File": name,
            "Type": kind,
            "Size (KB)": size_kb,
            "Seconds": round(seconds, 1),
            "Review flag": "-",
            "Status": "Failed",
            "ID": file_id,
        })
        return (
            message,
            build_status(kind, name, size_kb, seconds, error=str(exc)),
            None,
            history_rows(history),
            history,
        )

    seconds = time.perf_counter() - start
    flags = find_attention_terms(str(raw))
    history.append({
        "Time": datetime.now().strftime("%H:%M:%S"),
        "File": name,
        "Type": kind,
        "Size (KB)": size_kb,
        "Seconds": round(seconds, 1),
        "Review flag": ", ".join(flags) if flags else "-",
        "Status": "OK",
        "ID": file_id,
    })
    preview = file_path if kind == "image" else None
    return (
        format_result(raw, kind, name, file_id),
        build_status(kind, name, size_kb, seconds, flags=flags),
        preview,
        history_rows(history),
        history,
    )


def clear_session():
    return "", "", None, [], []


def export_history(history, fmt):
    if not history:
        raise gr.Error("Nothing to export yet - process a file first.")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(tempfile.gettempdir(), f"afyaplus_session_{stamp}.{fmt}")
    if fmt == "json":
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(history, fh, indent=2, ensure_ascii=False)
    else:
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=HISTORY_HEADERS)
            writer.writeheader()
            writer.writerows(history)
    return path


def build_demo():
    blocks = gr.Blocks(title="AfyaPlus Multimodal Intake Assistant")

    with blocks as demo:
        history_state = gr.State([])
        gr.HTML(HERO_HTML)
        gr.HTML(DISCLAIMER_HTML)

        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                with gr.Tabs():
                    with gr.Tab("Upload Image or Audio"):
                        file_in = gr.File(
                            label="Upload Clinic Photo, Medication Label, or Voice Note (.jpg/.png/.mp3/.wav)",
                            file_types=["image", "audio"],
                            type="filepath",
                        )
                        run_file = gr.Button("Analyse Intake File", variant="primary", elem_id="run-btn")
                    with gr.Tab("Record Voice Note"):
                        mic_in = gr.Audio(
                            sources=["microphone", "upload"],
                            type="filepath",
                            label="Record or Upload Health-Worker Voice Note",
                        )
                        run_mic = gr.Button("Transcribe & Extract Note", variant="primary")
                clear_btn = gr.Button("Clear Session", variant="secondary")
                preview = gr.Image(label="Uploaded Image Preview", interactive=False, height=240)

            with gr.Column(scale=6):
                status = gr.HTML(label="Processing Status")
                output = gr.Textbox(
                    label="Intake Assistant Result (Non-Diagnostic)",
                    lines=14,
                    interactive=False,
                )

        with gr.Accordion("Intake Session Log & Export", open=False):
            log = gr.Dataframe(headers=HISTORY_HEADERS, interactive=False, wrap=True)
            with gr.Row():
                fmt = gr.Radio(["csv", "json"], value="csv", label="Export format", scale=1)
                export_btn = gr.Button("Export Session Log", scale=1)
            export_file = gr.File(label="Download", interactive=False)

        outputs = [output, status, preview, log, history_state]
        run_file.click(handle_upload, [file_in, history_state], outputs)
        run_mic.click(handle_upload, [mic_in, history_state], outputs)
        clear_btn.click(clear_session, None, outputs)
        export_btn.click(export_history, [history_state, fmt], export_file)

    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.queue().launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        theme=THEME,
        css=CSS,
    )
