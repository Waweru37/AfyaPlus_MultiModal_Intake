# llm.py - DeepSeek (Token Harbor) / OpenRouter client for text + vision.
import os
import base64
import mimetypes
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def build_client():
    th_key = os.getenv("TOKENHARBOR_API_KEY")
    if th_key:
        return OpenAI(
            api_key=th_key,
            base_url=os.getenv("TOKENHARBOR_BASE_URL", "https://tokenharbor.ai/v1"),
        ), os.getenv("TOKENHARBOR_MODEL", "deepseek-v4.1-flash")

    or_key = os.getenv("OPENROUTER_API_KEY")
    if or_key:
        return OpenAI(
            api_key=or_key,
            base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        ), os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3-ultra-550b-a55b")

    return None, None


def image_data_url(path: str) -> str:
    """Encode an image as a data URL for the vision API."""
    mime, _ = mimetypes.guess_type(path)
    if not mime or not mime.startswith("image/"):
        mime = "image/jpeg"
    with open(path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def chat_text(system_prompt: str, user_text: str, temperature: float = 0.2, max_tokens: int = 300):
    client, model = build_client()
    if client is None:
        return "[offline] No provider key configured. Set one in .env."
    resp = client.chat.completions.create(
        model=model, temperature=temperature, max_tokens=max_tokens,
        messages=[{"role": "system", "content": system_prompt},
                  {"role": "user", "content": user_text}],
    )
    return resp.choices[0].message.content
