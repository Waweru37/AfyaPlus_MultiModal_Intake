# app.py - unified single-input router Gradio app.
# Dispatches image vs audio to the right pipeline (captioning or transcription),
# then optionally runs structured JSON extraction and returns a safe, labelled result.
def main():
    try:
        import gradio as gr
    except Exception as e:
        print(f"[skip] Gradio not installed ({type(e).__name__}). pip install gradio to use the UI.")
        return

    from router import process_input
    from field_report import build_field_report

    IMAGE_LABELS = {
        "clear": "Image captioned successfully (clear image).",
        "ambiguous": "Image captioned with low confidence — needs human review.",
        "out-of-scope": "Image appears out of scope for AfyaPlus intake.",
    }

    def handle_input(file_path):
        if file_path is None:
            return "Please upload an image or an audio file.", ""

        result = process_input(file_path)
        kind = "Image" if file_path.lower().endswith(
            (".jpg", ".jpeg", ".png", ".webp")) else "Audio"

        # Build a structured field report when possible (audio transcription → JSON fields)
        report = ""
        try:
            report = build_field_report(file_path)
        except Exception:
            report = "(structured extraction unavailable for this file)"

        label = IMAGE_LABELS.get("clear", "")
        if kind == "Image":
            label = "Image processed by the vision captioner."
        return f"## {kind} Result\n\n{result}\n\n---\n{label}", report

    with gr.Blocks(title="AfyaPlus Multimodal Intake Assistant") as demo:
        gr.Markdown("# AfyaPlus Multimodal Intake Assistant\n"
                    "Upload **one** image or audio file. Images are captioned; audio is "
                    "transcribed and key fields are extracted. All outputs are "
                    "informational only — not a medical diagnosis.")
        with gr.Row():
            with gr.Column():
                file_in = gr.File(label="Upload image or audio file")
                submit_btn = gr.Button("Process", variant="primary")
            with gr.Column():
                out_text = gr.Textbox(label="Result", lines=12)
                out_report = gr.Textbox(label="Extracted Fields (JSON)", lines=8)
        submit_btn.click(handle_input, file_in, [out_text, out_report])
        gr.Markdown("**Safety note:** Captions and transcripts are for operational "
                    "and informational purposes only. They are not a medical diagnosis.")

    demo.launch()


if __name__ == "__main__":
    main()
