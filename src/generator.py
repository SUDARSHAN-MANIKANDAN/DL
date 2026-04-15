from __future__ import annotations
import os
import json
import urllib.request
import urllib.error
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL", "gemma2:2b")

GRIEVANCE_ROUTES = {
    "ration"      : ("Food & Civil Supplies / PDS",              "https://pgportal.gov.in"),
    "pension"     : ("Ministry of Labour & Employment",           "https://cpgrams.gov.in"),
    "scholarship" : ("Ministry of Education / NSP",               "https://scholarships.gov.in"),
    "hospital"    : ("National Health Mission",                   "https://nhp.gov.in"),
    "electricity" : ("Ministry of Power / DISCOM",                "https://pgportal.gov.in"),
    "water"       : ("Ministry of Jal Shakti",                    "https://pgportal.gov.in"),
    "road"        : ("Ministry of Road Transport / PWD",          "https://pgportal.gov.in"),
    "scheme"      : ("Concerned Ministry / CPGRAMS",              "https://cpgrams.gov.in"),
    "corruption"  : ("CVC / ACB",                                 "https://cvc.gov.in"),
    "default"     : ("CPGRAMS — Central Public Grievance Portal", "https://cpgrams.gov.in"),
}

# Language instruction map
LANG_INSTRUCTIONS = {
    "hi": "Respond entirely in Hindi using Devanagari script.",
    "ta": "Respond entirely in Tamil script.",
    "en": "Respond in English.",
}


def route_grievance(query: str) -> tuple[str, str]:
    q = query.lower()
    for keyword, (dept, url) in GRIEVANCE_ROUTES.items():
        if keyword in q:
            return dept, url
    return GRIEVANCE_ROUTES["default"]


def build_context(schemes: list[dict]) -> str:
    lines = []
    for i, s in enumerate(schemes, 1):
        lines.append(f"[Scheme {i}]")
        lines.append(f"Name        : {s.get('name', 'N/A')}")
        lines.append(f"Sector      : {s.get('sector', 'N/A')}")
        lines.append(f"Level       : {s.get('level', 'N/A')}")
        lines.append(f"Ministry    : {s.get('ministry', 'N/A')}")
        lines.append(f"Description : {s.get('description', 'N/A')[:250]}")
        lines.append(f"Tags        : {s.get('tags', 'N/A')}")
        lines.append(f"Apply at    : {s.get('url', 'N/A')}")
        lines.append("")
    return "\n".join(lines)


def template_response(query, schemes, intent, grievance_dept="", grievance_url=""):
    parts = []

    if intent in ("scheme", "both") and schemes:
        parts.append("## 🏛️ Relevant Government Schemes\n")
        for i, s in enumerate(schemes, 1):
            name     = s.get("name", "Unknown")
            level    = s.get("level", "")
            desc     = s.get("description", "No description available.")[:200]
            tags     = s.get("tags", "")
            url      = s.get("url", "")
            ministry = s.get("ministry", "")
            parts.append(f"### {i}. {name}  [{level}]")
            if ministry:
                parts.append(f"**Ministry:** {ministry}")
            parts.append(f"**About:** {desc}")
            if tags:
                parts.append(f"**Eligibility:** {tags}")
            parts.append(f"**Apply / Learn more:** {url}")
            parts.append("")

    if intent in ("grievance", "both"):
        parts.append("## How to File Your Complaint\n")
        parts.append(f"**Route your complaint to:** {grievance_dept}")
        parts.append(f"**Official Portal:** {grievance_url}\n")
        parts.append("**Steps:**")
        parts.append("1. Visit the portal link above")
        parts.append("2. Register / login with your mobile number")
        parts.append("3. Select the department and sub-category")
        parts.append("4. Describe your issue clearly with dates and reference numbers")
        parts.append("5. Attach supporting documents (Aadhaar, receipts, photos)")
        parts.append("6. Submit and note the complaint / token number for tracking\n")

    if not parts:
        parts.append("Please describe your situation in more detail — "
                     "mention your occupation, state, and what kind of help you need.")

    return "\n".join(parts)


def _check_ollama() -> bool:
    try:
        req = urllib.request.Request(f"{OLLAMA_BASE_URL}/api/tags")
        with urllib.request.urlopen(req, timeout=3):
            return True
    except Exception:
        return False


def _available_models() -> list[str]:
    try:
        req = urllib.request.Request(f"{OLLAMA_BASE_URL}/api/tags")
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read())
            return [m["name"] for m in data.get("models", [])]
    except Exception:
        return []


def ollama_generate(query, schemes, intent, profile_dict, grievance_dept="", grievance_url="", response_lang="en"):
    if not _check_ollama():
        print("[Generator] Ollama not running — falling back to template.")
        return None

    available    = _available_models()
    model_to_use = OLLAMA_MODEL

    if model_to_use not in available:
        if not available:
            print("[Generator] No models found. Run: ollama pull gemma2:2b")
            return None
        model_to_use = available[0]
        print(f"[Generator] '{OLLAMA_MODEL}' not found. Using '{model_to_use}'.")

    context     = build_context(schemes) if schemes else "No schemes found."
    profile_str = ", ".join(f"{k}: {v}" for k, v in profile_dict.items() if v and k != "raw_query")
    griev_str   = (f"\nGrievance department: {grievance_dept}\nPortal: {grievance_url}"
                   if intent in ("grievance", "both") else "")

    # Pick language instruction
    lang_instruction = LANG_INSTRUCTIONS.get(response_lang, "Respond in English.")

    system_prompt = f"""You are a helpful AI assistant for Indian citizens.
Help people find government welfare schemes and file grievances.

Rules:
- Answer ONLY from the scheme context provided. Do not invent schemes.
- Use simple, clear language. Avoid bureaucratic jargon.
- Format using markdown (## headers, bullet points, **bold**).
- For each scheme: what it is, who qualifies, key benefits, and the apply link.
- Be empathetic — many users are from rural areas with limited resources.
- Keep response focused and practical.
- {lang_instruction}"""

    user_msg = f"""User profile: {profile_str or "not specified"}
Intent: {intent}
Query: "{query}"

Relevant schemes:
{context}{griev_str}

Provide a clear, formatted response."""

    payload = {
        "model"  : model_to_use,
        "stream" : False,
        "options": {
            "temperature": 0.3,
            "num_predict": 600,
            "num_ctx"    : 2048,
        },
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_msg},
        ],
    }

    try:
        data = json.dumps(payload).encode("utf-8")
        req  = urllib.request.Request(
            f"{OLLAMA_BASE_URL}/api/chat",
            data    = data,
            headers = {"Content-Type": "application/json"},
            method  = "POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            result = json.loads(resp.read())
            return result["message"]["content"].strip()
    except Exception as e:
        print(f"[Generator] Ollama error: {e}")
        return None


class ResponseGenerator:
    def generate(self, query, schemes, intent, profile_dict, response_lang="en") -> str:
        grievance_dept, grievance_url = "", ""
        if intent in ("grievance", "both"):
            grievance_dept, grievance_url = route_grievance(query)

        result = ollama_generate(
            query, schemes, intent, profile_dict,
            grievance_dept, grievance_url,
            response_lang=response_lang,
        )
        if result:
            return result

        return template_response(query, schemes, intent, grievance_dept, grievance_url)