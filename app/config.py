from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

KNOWLEDGE_DIR = ROOT_DIR / "1_Marketing"
DATA_DIR = ROOT_DIR / "data"
VECTOR_DIR = DATA_DIR / "vectorstores"
REGISTRY_FILE = DATA_DIR / "registro_campanas.txt"

CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.6-flash")
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2")
TOP_K = int(os.getenv("TOP_K", "4"))


def require_google_api_key() -> str:
    key = os.getenv("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError(
            "Falta GOOGLE_API_KEY. Crea un archivo .env desde .env.example antes de usar Gemini."
        )
    return key
