# caption_image.py - safe, non-diagnostic image caption using the vision API.
import sys
from llm import build_client, image_data_url, chat_text

DISCLAIMER = (
    "This description is for informational purposes only and is not a "
    "medical diagnosis. Please consult an AfyaPlus clinician for assessment."
)
SYSTEM_PROMPT = (
    "You are the AfyaPlus image captioning assistant. Describe only what is visibly "
    "present, in clear factual non-diagnostic language. Never diagnose, name a disease, "
    "infer severity, or recommend medication. If the image is unclear, say so. Always end "
    f"with exactly this sentence: '{DISCLAIMER}'"
)


def caption_image(path: str) -> str:
    client, model = build_client()
    if client is None:
        return "[offline] No provider key configured. Set one in .env."
    try:
        response = client.chat.completions.create(
            model=model,
            temperature=0.2,
            max_tokens=300,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "text", "text": "Describe this image for our clinical operations log."},
                    {"type": "image_url", "image_url": {"url": image_data_url(path)}},
                ]},
            ],
        )
        text = response.choices[0].message.content or "The image could not be described."
    except Exception as e:
        return (f"[vision unavailable] This provider/model could not caption the image "
                f"({type(e).__name__}). {DISCLAIMER}")

    if not text.strip().endswith(DISCLAIMER):
        text = text.rstrip() + "\n\n" + DISCLAIMER
    return text


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python caption_image.py <image-path>")
        raise SystemExit(0)
    print(caption_image(sys.argv[1]))
