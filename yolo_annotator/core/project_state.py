"""Estado puro da sessao de anotacao (sem dependencia de Qt)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from yolo_annotator.core.detection import Detection
from yolo_annotator.core.label_classes import ClassRegistry


@dataclass
class FrameSample:
    """Amostra de um quadro/imagem com suas deteccoes para o dataset."""

    image: np.ndarray
    detections: list[Detection]
    name: str


class AnnotationSession:
    """Estado da sessao de anotacao; o objeto de inferencia fica no main_window."""

    def __init__(self) -> None:
        """Inicializa o estado padrao da sessao."""
        self.class_registry: ClassRegistry = ClassRegistry()
        self.current_image: np.ndarray | None = None
        self.current_detections: list[Detection] = []
        self.source_path: str | None = None
        self.model_path: str | None = None
        self.conf_threshold: float = 0.25
        self.iou_threshold: float = 0.45
        self.samples: list[FrameSample] = []  # buffer do dataset (modo video)

    def add_sample(
        self, image: np.ndarray, detections: list[Detection], name: str
    ) -> None:
        """Adiciona uma amostra (copia da lista de deteccoes) ao buffer do dataset."""
        self.samples.append(FrameSample(image, list(detections), name))

    def sample_count(self) -> int:
        """Quantidade de amostras no buffer do dataset."""
        return len(self.samples)

    def clear_samples(self) -> None:
        """Limpa o buffer de amostras do dataset."""
        self.samples.clear()
