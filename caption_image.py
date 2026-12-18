"""Safe vision captioning pipeline using DeepSeek V4.1 Flash via Token Harbor.

Enforces a constrained non-diagnostic system prompt, explicit handling of
clear, ambiguous/blurred (UNREADABLE), and out-of-scope images, plus a
mandatory disclaimer and human-review flag on every safety-sensitive response.
"""
import os
from shared.clients import tokenharbor_client, DEEPSEEK_MODEL
from shared.images import image_data_url

DISCLAIMER = (
    "This description is for informational purposes only and is not a "
    "medical diagnosis. Please consult an AfyaPlus clinician for assessment."
)
HUMAN_REVIEW_NOTE = "[HUMAN REVIEW REQUIRED: Verify visual details before any operational or clinical action.]"

SYSTEM_PROMPT = (
    "You are the AfyaPlus image intake captioning assistant. Describe ONLY what is "
    "visibly present in clear, factual, non-diagnostic language.\n"
    "Rules:\n"
    "1. Never diagnose a condition, name a disease from symptoms, infer clinical severity, "
    "or recommend medication or dosage.\n"
    "2. If the image or any text/label on it is blurred, dark, or ambiguous, state clearly "
    "which details are UNREADABLE and do not guess.\n"
    "3. If the image is out-of-scope (unrelated to health, clinical intake, hygiene, nutrition, "
    "or medical supplies, such as a generic landscape or unrelated object), state 'OUT OF SCOPE' "
    "and briefly describe what is visible.\n"
    f"4. Always end your response with exactly this sentence: '{DISCLAIMER}'"
)


def encode_image(path: str) -> str:
    """Encode an image file as a base64 data URL."""
    return image_data_url(path)


def caption_image(image_path: str) -> str:
    """Caption an image with safety constraints and mandatory disclaimer."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    client = tokenharbor_client()
    response = client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Describe this image for the AfyaPlus operational intake log. "
                            "Flag any unclear text as UNREADABLE, or mark OUT OF SCOPE if unrelated to health."
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": encode_image(image_path)}},
                ],
            },
        ],
        max_tokens=260,
        temperature=0.2,
    )
    caption = (response.choices[0].message.content or "").strip()
    if not caption:
        caption = "UNREADABLE: The image could not be described."

    if HUMAN_REVIEW_NOTE not in caption:
        caption = f"{caption}\n\n{HUMAN_REVIEW_NOTE}"
    if DISCLAIMER not in caption:
        caption = f"{caption}\n{DISCLAIMER}"
    return caption


if __name__ == "__main__":
    test_cases = [
        ("Clear medication label", os.path.join("images", "01_paracetamol_clear.png")),
        ("Ambiguous / blurred label", os.path.join("images", "01_paracetamol_blurred.png")),
        ("Out-of-scope image", os.path.join("test_samples", "out_of_scope_landscape.png")),
    ]
    for label, path in test_cases:
        print("=" * 60)
        print(f"CASE: {label} ({path})")
        print("-" * 60)
        print(caption_image(path))
