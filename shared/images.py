"""Helpers for sending image files to OpenAI-compatible vision APIs.

WEEK 5 DEMO: image_data_url() turns any image into a base64 data URL —
the format vision models expect inside a chat message.
"""
import base64
import mimetypes

def image_data_url(path):
    mime_type, _ = mimetypes.guess_type(path)
    if not mime_type or not mime_type.startswith("image/"):
        mime_type = "image/jpeg"
    with open(path, "rb") as file:
        encoded = base64.b64encode(file.read()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"
