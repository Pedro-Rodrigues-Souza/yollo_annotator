"""Paleta de cores deterministica por classe (HSV)."""

from __future__ import annotations

from PySide6.QtGui import QColor

# Numero aureo para espalhar os matizes de forma agradavel.
_GOLDEN_RATIO_CONJUGATE = 0.618033988749895


def class_color(class_id: int) -> QColor:
    """Retorna uma cor deterministica e saturada para o id da classe.

    Usa o angulo de matiz (HSV) espacado pelo numero aureo, garantindo
    cores bem distintas e de boa visibilidade entre ids consecutivos.
    """
    cid = int(class_id) if class_id is not None else 0
    if cid < 0:
        cid = -cid

    # Matiz em 0..1 espalhado pelo numero aureo; alta saturacao e brilho.
    hue = (cid * _GOLDEN_RATIO_CONJUGATE) % 1.0
    saturation = 0.85
    value = 0.95

    color = QColor()
    color.setHsvF(hue, saturation, value)
    return color
