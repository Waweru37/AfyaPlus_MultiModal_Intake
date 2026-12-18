"""Shared API clients for the AfyaPlus Multimodal Intake Assistant.

Primary cloud vision & chat model: DeepSeek V4.1 Flash via Token Harbor.
Fallback text/JSON extraction model: NVIDIA Nemotron via OpenRouter.
Local models (OpenCLIP, Faster-Whisper, Sentence Transformers) run offline.
"""
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)

TOKENHARBOR_BASE_URL = os.getenv("TOKENHARBOR_BASE_URL", "https://tokenharbor.ai/v1")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-v4.1-flash:free")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free")


def tokenharbor_client() -> OpenAI:
    """Create the Token Harbor client; fail early if the key is missing."""
    key = os.getenv("TOKENHARBOR_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "TOKENHARBOR_API_KEY is missing. Copy .env.example to .env and add your key."
        )
    return OpenAI(api_key=key, base_url=TOKENHARBOR_BASE_URL, timeout=30.0)


def openrouter_client() -> OpenAI:
    """Create the OpenRouter fallback client for text/JSON extraction."""
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is missing.")
    return OpenAI(
        api_key=key,
        base_url=OPENROUTER_BASE_URL,
        timeout=30.0,
        default_headers={
            "HTTP-Referer": os.getenv("OPENROUTER_HTTP_REFERER", "https://afyaplus.health"),
            "X-Title": os.getenv("OPENROUTER_APP_TITLE", "AfyaPlus Multimodal Intake"),
        },
    )


def get_text_client():
    """Return (client, model_name, provider_label) preferring Token Harbor, falling back to OpenRouter."""
    if os.getenv("TOKENHARBOR_API_KEY", "").strip():
        return tokenharbor_client(), DEEPSEEK_MODEL, "Token Harbor"
    if os.getenv("OPENROUTER_API_KEY", "").strip():
        return openrouter_client(), OPENROUTER_MODEL, "OpenRouter"
    raise RuntimeError("Configure TOKENHARBOR_API_KEY or OPENROUTER_API_KEY in .env.")
