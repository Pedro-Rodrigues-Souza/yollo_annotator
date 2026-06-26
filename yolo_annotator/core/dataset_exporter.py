"""Exportador de dataset no formato YOLOv8.

Escreve a estrutura:
    <out>/images/*.jpg
    <out>/labels/*.txt
    <out>/data.yaml

Usa OpenCV (cv2) para salvar imagens se disponivel; caso contrario
usa Pillow (PIL.Image), que esta sempre instalado. As imagens trafegam
como numpy.ndarray RGB uint8 (H, W, 3).
"""

from __future__ import annotations

import os

import numpy as np

from yolo_annotator.core.detection import Detection

# Import opcional do OpenCV (acelera a escrita; PIL e o fallback).
try:
    import cv2  # type: ignore

    HAS_CV2 = True
except Exception:  # pragma: no cover - depende do ambiente
    HAS_CV2 = False

# Pillow e usado como fallback (sempre disponivel no projeto).
try:
    from PIL import Image  # type: ignore

    HAS_PIL = True
except Exception:  # pragma: no cover - depende do ambiente
    HAS_PIL = False


class YoloDatasetExporter:
    """Escreve um dataset no formato YOLOv8 a partir de imagens e deteccoes."""

    def __init__(self, output_dir: str, class_names: list[str]) -> None:
        """Inicializa o exportador.

        Args:
            output_dir: Diretorio raiz de saida do dataset.
            class_names: Lista de nomes das classes (ordem = ids).
        """
        self.output_dir: str = output_dir
        self.class_names: list[str] = list(class_names) if class_names else ["objeto"]
        self._count: int = 0

    # ------------------------------------------------------------------ #
    # Estrutura de diretorios
    # ------------------------------------------------------------------ #
    @property
    def images_dir(self) -> str:
        """Caminho da pasta de imagens."""
        return os.path.join(self.output_dir, "images")

    @property
    def labels_dir(self) -> str:
        """Caminho da pasta de rotulos."""
        return os.path.join(self.output_dir, "labels")

    def ensure_dirs(self) -> None:
        """Cria os diretorios de saida se ainda nao existirem."""
        os.makedirs(self.images_dir, exist_ok=True)
        os.makedirs(self.labels_dir, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Escrita de amostras
    # ------------------------------------------------------------------ #
    def add_sample(
        self,
        image: np.ndarray,
        detections: list[Detection],
        stem: str | None = None,
    ) -> str:
        """Salva uma imagem e seu arquivo de rotulos YOLO.

        Args:
            image: Imagem RGB uint8 (H, W, 3).
            detections: Lista de deteccoes desta imagem.
            stem: Nome base do arquivo (sem extensao). Se None, gera
                um nome automatico do tipo 'img_0001'.

        Returns:
            O stem (nome base) efetivamente usado.
        """
        self.ensure_dirs()

        if not stem:
            stem = f"img_{self._count + 1:04d}"

        h, w = int(image.shape[0]), int(image.shape[1])

        # Salva a imagem (.jpg).
        image_path = os.path.join(self.images_dir, f"{stem}.jpg")
        self._write_image(image, image_path)

        # Salva os rotulos (.txt) com uma linha por deteccao.
        label_path = os.path.join(self.labels_dir, f"{stem}.txt")
        lines = [det.to_yolo_line(w, h) for det in detections]
        with open(label_path, "w", encoding="utf-8") as fp:
            if lines:
                fp.write("\n".join(lines) + "\n")

        self._count += 1
        return stem

    def _write_image(self, image: np.ndarray, path: str) -> None:
        """Grava a imagem em disco usando cv2 (BGR) ou PIL (fallback)."""
        arr = np.ascontiguousarray(image, dtype=np.uint8)

        if HAS_CV2:
            # cv2 espera BGR; nossa imagem esta em RGB.
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            cv2.imwrite(path, bgr)
            return

        if HAS_PIL:
            Image.fromarray(arr, mode="RGB").save(path, format="JPEG")
            return

        # Sem nenhuma biblioteca de imagem disponivel: registra apenas o rotulo.
        raise RuntimeError(
            "Nenhuma biblioteca de imagem disponivel (instale Pillow ou opencv-python)."
        )

    # ------------------------------------------------------------------ #
    # data.yaml
    # ------------------------------------------------------------------ #
    def write_data_yaml(self) -> str:
        """Escreve o arquivo data.yaml e retorna o caminho.

        Returns:
            Caminho completo do data.yaml gerado.
        """
        self.ensure_dirs()
        path = os.path.join(self.output_dir, "data.yaml")

        names = self.class_names
        names_str = ", ".join(f"'{n}'" for n in names)

        content = (
            "# Dataset YOLOv8 gerado pelo YOLO Annotator\n"
            "train: images\n"
            "val: images\n"
            f"nc: {len(names)}\n"
            f"names: [{names_str}]\n"
        )
        with open(path, "w", encoding="utf-8") as fp:
            fp.write(content)
        return path

    # ------------------------------------------------------------------ #
    # Finalizacao / contadores
    # ------------------------------------------------------------------ #
    def finalize(self) -> str:
        """Garante os diretorios e escreve o data.yaml.

        Returns:
            O diretorio de saida do dataset.
        """
        self.ensure_dirs()
        self.write_data_yaml()
        return self.output_dir

    def sample_count(self) -> int:
        """Numero de amostras adicionadas ate o momento."""
        return self._count
