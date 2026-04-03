"""
ai_diagnosis.py
---------------
Sends the denoised medical image to Groq API and returns
a hypothetical educational diagnostic suggestion.

HOW TO SET UP (free, no credit card needed)
--------------------------------------------
1. Go to  console.groq.com
2. Sign in / create a free account
3. Click "API Keys" -> "Create API Key"
4. Copy the key and paste it below where it says YOUR_KEY_HERE

IMPORTANT DISCLAIMER
--------------------
All output is hypothetical and educational only.
It is NOT a medical diagnosis. Always consult a qualified physician.
"""

import base64
import json
import urllib.request
import urllib.error
import numpy as np
from PIL import Image
import io

# ── Paste your Groq API key here ──────────────────────────────────────────────
API_KEY = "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"
# ─────────────────────────────────────────────────────────────────────────────

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

PROMPT = """You are an AI assistant helping medical students understand medical images.
Provide a hypothetical educational analysis of this medical scan.

CRITICAL: Always start with exactly this line:
"HYPOTHETICAL EDUCATIONAL ANALYSIS ONLY — Not a medical diagnosis."

Then cover:
1. What type of scan this appears to be (X-ray, CT, MRI, dental, ultrasound, etc.)
2. The anatomical structures that are visible
3. Any notable patterns, densities, or features worth pointing out
4. What a radiologist or clinician might typically focus on in this type of image

End with exactly:
"Please consult a qualified radiologist or physician for actual diagnosis."

Rules:
- Keep the response between 150 and 200 words
- Use plain language, avoid heavy jargon
- Never claim certainty — use words like appears, suggests, may indicate
- Do not provide actual diagnoses or treatment recommendations
"""


def get_diagnosis(image_array: np.ndarray) -> dict:
    """
    Send image to Groq and return diagnosis result.

    Parameters
    ----------
    image_array : np.ndarray
        Grayscale uint8 image (H x W)

    Returns
    -------
    dict:
        success : bool
        text    : str  — diagnosis text (if success)
        error   : str  — error message  (if not success)
    """

    # ── Check key is set ──────────────────────────────────────────────────────
    if API_KEY == "YOUR_KEY_HERE" or not API_KEY.strip():
        return {
            "success": False,
            "error": (
                "Groq API key not set.\n\n"
                "To enable AI diagnosis (free):\n"
                "  1. Go to  console.groq.com\n"
                "  2. Sign in with your account\n"
                "  3. Click 'API Keys'  ->  'Create API Key'\n"
                "  4. Copy the key\n"
                "  5. Open  ai_diagnosis.py  in Notepad\n"
                "  6. Replace  YOUR_KEY_HERE  with your key\n"
                "  7. Save the file and restart the app"
            ),
        }

    try:
        # ── Convert image to base64 PNG ───────────────────────────────────────
        pil_img = Image.fromarray(image_array.astype(np.uint8)).convert("RGB")
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        image_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        # ── Build Groq request payload ────────────────────────────────────────
        payload = {
            "model": "meta-llama/llama-4-scout-17b-16e-instruct",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{image_b64}"
                            }
                        },
                        {
                            "type": "text",
                            "text": PROMPT
                        }
                    ]
                }
            ],
            "max_tokens": 400,
            "temperature": 0.4,
        }

        body = json.dumps(payload).encode("utf-8")
        req  = urllib.request.Request(
            GROQ_URL,
            data=body,
            headers={
                "Content-Type":  "application/json",
                "Authorization": f"Bearer {API_KEY}",
                "User-Agent":    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            },
            method="POST",
        )

        # ── Send request ──────────────────────────────────────────────────────
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            text = data["choices"][0]["message"]["content"]
            return {"success": True, "text": text.strip()}

    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="ignore")

        if e.code == 401:
            return {
                "success": False,
                "error": (
                    "Invalid API key.\n\n"
                    "Your key was not accepted by Groq.\n"
                    "Please check you copied it correctly from console.groq.com\n"
                    "and that it is pasted inside the quotes in ai_diagnosis.py."
                ),
            }
        if e.code == 429:
            return {
                "success": False,
                "error": (
                    "Rate limit reached.\n\n"
                    "Free tier allows 14,400 requests per day.\n"
                    "Wait a moment and try again."
                ),
            }
        return {
            "success": False,
            "error": f"API error {e.code}:\n{body[:300]}",
        }

    except Exception as e:
        return {"success": False, "error": str(e)}