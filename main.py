"""Ponto de entrada. Uso: python main.py [--smoke]"""
from __future__ import annotations

import os
import sys

# Garante que a raiz do projeto esteja no sys.path para achar o pacote.
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from yolo_annotator.app import run  # noqa: E402

if __name__ == "__main__":
    sys.exit(run(sys.argv))
