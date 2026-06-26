"""Fonte de video com navegacao quadro-a-quadro e fallback de demonstracao."""
from __future__ import annotations

import numpy as np

# Import opcional protegido: o app deve rodar mesmo sem opencv.
try:
    import cv2  # type: ignore

    HAS_CV2 = True
except Exception:  # pragma: no cover - depende do ambiente
    cv2 = None  # type: ignore
    HAS_CV2 = False

# Numero fixo de quadros sinteticos no modo demonstracao.
_DEMO_FRAME_COUNT = 30
_DEMO_WIDTH = 640
_DEMO_HEIGHT = 480


class VideoSource:
    """Navegacao quadro-a-quadro de um video.

    Usa cv2 quando disponivel; caso contrario gera quadros sinteticos
    (gradiente colorido + numero do frame) para a interface continuar usavel.
    """

    def __init__(self) -> None:
        self._capture = None  # cv2.VideoCapture quando aberto
        self._path: str | None = None
        self._is_open: bool = False
        self._demo: bool = False
        self._frame_count: int = 0
        self._index: int = 0

    # ------------------------------------------------------------------ abrir
    def open(self, path: str) -> bool:
        """Abre o video. Nunca lanca; usa modo demo se cv2 ausente ou falha."""
        self.release()
        self._path = path

        if HAS_CV2 and path:
            try:
                capture = cv2.VideoCapture(path)
                if capture is not None and capture.isOpened():
                    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                    if total <= 0:
                        total = self._count_frames(capture)
                    if total > 0:
                        self._capture = capture
                        self._frame_count = total
                        self._is_open = True
                        self._demo = False
                        self._index = 0
                        return True
                    capture.release()
                else:
                    if capture is not None:
                        capture.release()
            except Exception:
                pass

        # Fallback: modo demonstracao com numero fixo de quadros.
        self._demo = True
        self._is_open = True
        self._frame_count = _DEMO_FRAME_COUNT
        self._index = 0
        return True

    @staticmethod
    def _count_frames(capture) -> int:
        """Conta quadros lendo o video quando o metadata nao informa o total."""
        count = 0
        try:
            while True:
                ok, _ = capture.read()
                if not ok:
                    break
                count += 1
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        except Exception:
            pass
        return count

    # ------------------------------------------------------------------ estado
    def is_open(self) -> bool:
        return self._is_open

    def is_demo(self) -> bool:
        return self._demo

    def path(self) -> str | None:
        return self._path

    def frame_count(self) -> int:
        return self._frame_count

    def current_index(self) -> int:
        return self._index

    # ------------------------------------------------------------------ frames
    def frame_at(self, index: int) -> np.ndarray | None:
        """Retorna o quadro no indice dado como RGB uint8, ou None se invalido."""
        if not self._is_open:
            return None
        if index < 0 or index >= self._frame_count:
            return None

        if self._demo:
            return self._demo_frame(index)

        try:
            self._capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = self._capture.read()
            if not ok or frame is None:
                return None
            # cv2 entrega BGR; converte para RGB.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return np.ascontiguousarray(rgb.astype(np.uint8))
        except Exception:
            return None

    def current_frame(self) -> np.ndarray | None:
        """Retorna o quadro do indice atual."""
        return self.frame_at(self._index)

    def next(self) -> np.ndarray | None:
        """Avanca um quadro. Retorna None se ja estiver no fim."""
        if not self._is_open:
            return None
        if self._index >= self._frame_count - 1:
            return None
        self._index += 1
        return self.frame_at(self._index)

    def prev(self) -> np.ndarray | None:
        """Retrocede um quadro. Retorna None se ja estiver no inicio."""
        if not self._is_open:
            return None
        if self._index <= 0:
            return None
        self._index -= 1
        return self.frame_at(self._index)

    def seek(self, index: int) -> np.ndarray | None:
        """Posiciona no indice (limitado ao intervalo valido) e retorna o quadro."""
        if not self._is_open:
            return None
        if self._frame_count <= 0:
            return None
        clamped = max(0, min(index, self._frame_count - 1))
        self._index = clamped
        return self.frame_at(self._index)

    def release(self) -> None:
        """Libera o recurso de video e reinicia o estado."""
        if self._capture is not None:
            try:
                self._capture.release()
            except Exception:
                pass
        self._capture = None
        self._path = None
        self._is_open = False
        self._demo = False
        self._frame_count = 0
        self._index = 0

    # ------------------------------------------------------------------- demo
    @staticmethod
    def _demo_frame(index: int) -> np.ndarray:
        """Gera um quadro sintetico: gradiente colorido que varia com o frame."""
        h, w = _DEMO_HEIGHT, _DEMO_WIDTH
        # Gradiente horizontal/vertical deslocado pelo numero do frame.
        xs = np.linspace(0, 255, w, dtype=np.float32)
        ys = np.linspace(0, 255, h, dtype=np.float32)
        grid_x = np.tile(xs, (h, 1))
        grid_y = np.tile(ys[:, np.newaxis], (1, w))

        shift = (index * 8) % 256
        red = np.clip((grid_x + shift) % 256, 0, 255)
        green = np.clip((grid_y + shift) % 256, 0, 255)
        blue = np.full((h, w), (index * 6) % 256, dtype=np.float32)

        frame = np.stack([red, green, blue], axis=2).astype(np.uint8)
        VideoSource._draw_frame_number(frame, index)
        return np.ascontiguousarray(frame)

    @staticmethod
    def _draw_frame_number(frame: np.ndarray, index: int) -> None:
        """Desenha o numero do frame no canto. Usa cv2 se houver, senao blocos."""
        text = f"Frame {index + 1}"
        if HAS_CV2:
            try:
                cv2.putText(
                    frame,
                    text,
                    (16, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                return
            except Exception:
                pass
        # Fallback sem cv2: marca um bloco branco proporcional ao indice.
        h, w = frame.shape[:2]
        bar_w = int((index + 1) / _DEMO_FRAME_COUNT * (w - 32))
        bar_w = max(8, min(bar_w, w - 32))
        frame[16:32, 16 : 16 + bar_w] = 255
