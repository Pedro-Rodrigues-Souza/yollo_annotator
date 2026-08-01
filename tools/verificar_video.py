"""Verificacao do fluxo de video (OpenCV) de ponta a ponta.

Cria um video de teste com quadros de brilho crescente (frame i ~ i*10),
abre via VideoSource e confere navegacao (next/prev/seek/limites). Em seguida
exercita o fluxo no app: abrir video -> navegar -> validar quadros ->
exportar dataset YOLOv8.

Uso: python tools/verificar_video.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.name == "nt":
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np

from yolo_annotator.core.video_source import VideoSource

N_FRAMES = 24
W, H = 320, 240


def make_test_video(path: str) -> None:
    """Gera um .mp4 com N_FRAMES quadros de brilho i*10 (cinza solido)."""
    import cv2

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, 10.0, (W, H))
    if not writer.isOpened():
        raise RuntimeError("VideoWriter nao abriu (codec mp4v indisponivel)")
    for i in range(N_FRAMES):
        frame = np.full((H, W, 3), i * 10, dtype=np.uint8)  # BGR cinza
        writer.write(frame)
    writer.release()


def brightness(frame) -> float:
    return float(frame.mean())


def test_video_source(path: str) -> None:
    vs = VideoSource()
    assert VideoSource.is_available(), "opencv nao disponivel"
    assert vs.open(path), f"open falhou: {vs.last_error}"
    assert vs.is_open()
    # frame_count pode variar +-1 conforme o codec.
    assert abs(vs.frame_count() - N_FRAMES) <= 1, f"frame_count={vs.frame_count()}"
    print(f"OK  : video aberto, {vs.frame_count()} quadros ({W}x{H})")

    f0 = vs.current_frame()
    assert f0 is not None and f0.shape == (H, W, 3) and f0.dtype == np.uint8
    assert vs.current_index() == 0
    assert brightness(f0) < 12, f"frame 0 brilho {brightness(f0):.1f}"
    print("OK  : quadro 0 (RGB uint8, shape correto)")

    # next sequencial: brilho deve subir ~10 por quadro.
    f1 = vs.next()
    assert f1 is not None and vs.current_index() == 1
    assert abs(brightness(f1) - 10) < 12, f"frame 1 brilho {brightness(f1):.1f}"
    f2 = vs.next()
    assert vs.current_index() == 2 and abs(brightness(f2) - 20) < 12
    print("OK  : next() avanca sequencialmente (brilho cresce)")

    # prev volta um quadro.
    fp = vs.prev()
    assert vs.current_index() == 1 and abs(brightness(fp) - 10) < 12
    print("OK  : prev() retrocede corretamente")

    # seek para um quadro arbitrario.
    fs = vs.seek(15)
    assert vs.current_index() == 15 and abs(brightness(fs) - 150) < 14, \
        f"seek(15) idx={vs.current_index()} brilho={brightness(fs):.1f}"
    print("OK  : seek(15) posiciona no quadro certo")

    # limites: prev no inicio e next no fim retornam None.
    vs.seek(0)
    assert vs.prev() is None, "prev no inicio deveria ser None"
    vs.seek(vs.frame_count() - 1)
    assert vs.next() is None, "next no fim deveria ser None"
    print("OK  : limites (inicio/fim) tratados")
    vs.release()
    assert not vs.is_open()


def test_app_flow(path: str) -> None:
    from PIL import Image  # noqa: F401 (garante dependencia)
    from yolo_annotator.app import create_app
    from yolo_annotator.core.dataset_exporter import YoloDatasetExporter
    from yolo_annotator.main_window import MainWindow

    app = create_app(["verificar", "--smoke"])  # noqa: F841
    win = MainWindow()

    assert win.video.open(path), f"app nao abriu video: {win.video.last_error}"
    win.session.source_path = path
    win.goto(2)
    win._display_frame(win.video.current_frame())  # sem modelo: so exibe

    # Navega e valida 3 quadros (adiciona ao dataset).
    for _ in range(3):
        win._validate_frame()
        win._video_next()
    assert win.session.sample_count() == 3, f"samples={win.session.sample_count()}"
    print(f"OK  : navegacao + validacao de quadros (dataset={win.session.sample_count()})")

    # Exporta o dataset acumulado.
    out_dir = os.path.join(os.environ.get("TEMP", ROOT), "dataset_video_teste")
    exporter = YoloDatasetExporter(out_dir, win.session.class_registry.names())
    exporter.ensure_dirs()
    for sample in win.session.samples:
        exporter.add_sample(sample.image, sample.detections, None)
    yaml_path = exporter.finalize()
    imgs = os.listdir(os.path.join(out_dir, "images"))
    assert len(imgs) == 3 and os.path.exists(yaml_path), "exportacao incompleta"
    print(f"OK  : dataset de video exportado ({len(imgs)} imagens) em {out_dir}")


def main() -> int:
    scratch = os.environ.get("TEMP", ROOT)
    video_path = os.path.join(scratch, "video_teste.mp4")
    make_test_video(video_path)
    print(f"Video de teste criado: {video_path}")
    test_video_source(video_path)
    test_app_flow(video_path)
    print("\nFLUXO DE VIDEO COMPLETO: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
