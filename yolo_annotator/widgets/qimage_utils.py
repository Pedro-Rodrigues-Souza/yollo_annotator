"""Conversao de numpy.ndarray (RGB uint8) para QImage/QPixmap."""

from __future__ import annotations

import numpy as np
from PySide6.QtGui import QImage, QPixmap


def ndarray_to_qimage(arr: np.ndarray) -> QImage:
    """Converte um array RGB uint8 de shape (H, W, 3) em QImage.

    Usa o formato Format_RGB888 e faz .copy() para que a QImage nao
    dependa do buffer numpy original (que pode ser liberado).
    """
    if arr is None:
        return QImage()

    # Garante dtype uint8 e contiguidade na memoria.
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    arr = np.ascontiguousarray(arr)

    # Suporta imagem em tons de cinza (H, W) expandindo para 3 canais.
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)

    if arr.ndim != 3 or arr.shape[2] != 3:
        return QImage()

    height, width, _ = arr.shape
    bytes_per_line = 3 * width
    image = QImage(arr.data, width, height, bytes_per_line, QImage.Format_RGB888)
    return image.copy()


def ndarray_to_qpixmap(arr: np.ndarray) -> QPixmap:
    """Converte um array RGB uint8 em QPixmap."""
    return QPixmap.fromImage(ndarray_to_qimage(arr))
