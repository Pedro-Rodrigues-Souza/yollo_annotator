"""Fonte de video: navegacao quadro-a-quadro via OpenCV.

Le um arquivo de video e entrega os quadros como numpy RGB uint8. O avanco
('next') usa leitura sequencial (exata e rapida); retroceder ou pular usa
posicionamento por indice. Requer o pacote opencv-python.
"""
from __future__ import annotations

import numpy as np

# OpenCV e necessario para a leitura de video.
try:
    import cv2  # type: ignore

    HAS_CV2 = True
except Exception:  # pragma: no cover - depende do ambiente
    cv2 = None  # type: ignore
    HAS_CV2 = False


class VideoSource:
    """Navegacao quadro-a-quadro de um arquivo de video (OpenCV)."""

    def __init__(self) -> None:
        self._capture = None  # cv2.VideoCapture quando aberto
        self._path: str | None = None
        self._is_open: bool = False
        self._frame_count: int = 0
        self._index: int = -1  # indice do quadro exibido (-1 = nenhum ainda)
        self._pos: int = 0  # indice que o proximo cap.read() retornara
        self._current: np.ndarray | None = None  # cache do quadro atual
        self.last_error: str = ""

    @staticmethod
    def is_available() -> bool:
        """True se o OpenCV esta instalado."""
        return HAS_CV2

    # ------------------------------------------------------------------ abrir
    def open(self, path: str) -> bool:
        """Abre o video. Retorna False e preenche last_error em caso de falha."""
        self.release()
        self.last_error = ""

        if not HAS_CV2:
            self.last_error = (
                "O pacote 'opencv-python' nao esta instalado.\n"
                "Instale com: pip install opencv-python"
            )
            return False
        if not path:
            self.last_error = "Nenhum caminho de video informado."
            return False

        try:
            capture = cv2.VideoCapture(path)
        except Exception as exc:  # pragma: no cover
            self.last_error = f"Erro ao abrir o video:\n{exc}"
            return False

        if capture is None or not capture.isOpened():
            if capture is not None:
                capture.release()
            self.last_error = (
                "Nao foi possivel abrir o video. Verifique o arquivo/codec."
            )
            return False

        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            total = self._count_frames(capture)

        self._capture = capture
        self._path = path
        self._frame_count = max(0, total)
        self._is_open = True
        self._index = 0
        self._pos = 0
        self._current = None
        return True

    @staticmethod
    def _count_frames(capture) -> int:
        """Conta quadros lendo o video (fallback quando o metadata nao informa)."""
        count = 0
        try:
            while True:
                ok = capture.grab()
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

    def path(self) -> str | None:
        return self._path

    def frame_count(self) -> int:
        return self._frame_count

    def current_index(self) -> int:
        return max(0, self._index)

    # ------------------------------------------------------------------ frames
    def _read_at(self, target: int) -> np.ndarray | None:
        """Decodifica o quadro 'target' (sequencial quando possivel) como RGB."""
        if self._capture is None:
            return None
        try:
            if target != self._pos:
                # Pulo: reposiciona o decodificador.
                self._capture.set(cv2.CAP_PROP_POS_FRAMES, target)
                self._pos = target
            ok, frame = self._capture.read()
            if not ok or frame is None:
                return None
            self._pos += 1
            self._index = target
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self._current = np.ascontiguousarray(rgb.astype(np.uint8))
            return self._current
        except Exception:
            return None

    def frame_at(self, index: int) -> np.ndarray | None:
        """Retorna o quadro no indice dado (RGB uint8), ou None se invalido."""
        if not self._is_open:
            return None
        if index < 0:
            return None
        if self._frame_count > 0 and index >= self._frame_count:
            return None
        return self._read_at(index)

    def current_frame(self) -> np.ndarray | None:
        """Retorna o quadro atual (decodifica o primeiro na primeira chamada)."""
        if not self._is_open:
            return None
        if self._current is not None and self._index >= 0:
            return self._current
        return self._read_at(max(0, self._index))

    def next(self) -> np.ndarray | None:
        """Avanca um quadro (leitura sequencial). None se ja estiver no fim."""
        if not self._is_open:
            return None
        if self._frame_count > 0 and self._index >= self._frame_count - 1:
            return None
        return self._read_at(self._index + 1)

    def prev(self) -> np.ndarray | None:
        """Retrocede um quadro. None se ja estiver no inicio."""
        if not self._is_open or self._index <= 0:
            return None
        return self._read_at(self._index - 1)

    def seek(self, index: int) -> np.ndarray | None:
        """Posiciona no indice (limitado ao intervalo valido) e retorna o quadro."""
        if not self._is_open:
            return None
        upper = (self._frame_count - 1) if self._frame_count > 0 else index
        clamped = max(0, min(index, upper))
        return self._read_at(clamped)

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
        self._frame_count = 0
        self._index = -1
        self._pos = 0
        self._current = None
