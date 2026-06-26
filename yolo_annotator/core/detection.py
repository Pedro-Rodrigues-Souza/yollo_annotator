"""Estrutura de dados de uma deteccao (caixa delimitadora)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Detection:
    """Caixa delimitadora com coordenadas em PIXELS da imagem (x1<x2, y1<y2)."""

    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = 1.0

    @property
    def width(self) -> float:
        """Largura em pixels."""
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        """Altura em pixels."""
        return self.y2 - self.y1

    @property
    def cx(self) -> float:
        """Centro horizontal em pixels."""
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        """Centro vertical em pixels."""
        return (self.y1 + self.y2) / 2.0

    def normalized(self) -> None:
        """Garante x1<=x2 e y1<=y2 (troca os valores se necessario)."""
        if self.x1 > self.x2:
            self.x1, self.x2 = self.x2, self.x1
        if self.y1 > self.y2:
            self.y1, self.y2 = self.y2, self.y1

    def clamp(self, img_w: int, img_h: int) -> "Detection":
        """Retorna copia com coordenadas limitadas a [0, img_w] e [0, img_h]."""
        x1 = min(max(self.x1, 0.0), float(img_w))
        y1 = min(max(self.y1, 0.0), float(img_h))
        x2 = min(max(self.x2, 0.0), float(img_w))
        y2 = min(max(self.y2, 0.0), float(img_h))
        return Detection(self.class_id, x1, y1, x2, y2, self.confidence)

    def to_yolo(self, img_w: int, img_h: int) -> tuple[int, float, float, float, float]:
        """Converte para formato YOLO normalizado: (class_id, xc, yc, w, h) em 0..1."""
        xc = self.cx / img_w
        yc = self.cy / img_h
        w = self.width / img_w
        h = self.height / img_h
        return (self.class_id, xc, yc, w, h)

    def to_yolo_line(self, img_w: int, img_h: int) -> str:
        """Linha de rotulo YOLO: 'class_id xc yc w h' com 6 casas decimais."""
        class_id, xc, yc, w, h = self.to_yolo(img_w, img_h)
        return f"{class_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"

    @classmethod
    def from_yolo(
        cls,
        class_id: int,
        xc: float,
        yc: float,
        w: float,
        h: float,
        img_w: int,
        img_h: int,
        confidence: float = 1.0,
    ) -> "Detection":
        """Cria uma Detection a partir de valores YOLO normalizados (0..1)."""
        bw = w * img_w
        bh = h * img_h
        cx = xc * img_w
        cy = yc * img_h
        x1 = cx - bw / 2.0
        y1 = cy - bh / 2.0
        x2 = cx + bw / 2.0
        y2 = cy + bh / 2.0
        return cls(class_id, x1, y1, x2, y2, confidence)
