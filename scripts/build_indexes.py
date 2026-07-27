"""Construye los tres índices vectoriales de forma reproducible."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app.knowledge import KNOWLEDGE_BASES, build_index


def main() -> None:
    for base in KNOWLEDGE_BASES.values():
        count = build_index(base)
        print(f"{base.key}: {count} fragmentos indexados")


if __name__ == "__main__":
    main()

