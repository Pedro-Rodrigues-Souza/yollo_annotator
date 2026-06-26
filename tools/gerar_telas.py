"""Gera capturas de tela (PNG) de todas as telas e dialogos do YOLO Annotator.

Roda em modo headless (QT_QPA_PLATFORM=offscreen) e salva as imagens em
docs/telas/ para uso no relatorio. Usa dados de demonstracao (imagem sintetica
e caixas pre-definidas) para que as telas fiquem ilustrativas.

Uso:
    python tools/gerar_telas.py
"""
from __future__ import annotations

import os
import sys

# Garante modo headless ANTES de importar Qt.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# O plugin offscreen do Windows nao popula a base de fontes; apontamos a pasta
# de fontes do sistema para que "Segoe UI" (usada na folha de estilo) renderize.
if os.name == "nt":
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

# Raiz do projeto no sys.path.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
from PySide6.QtWidgets import QApplication

from yolo_annotator.app import create_app
from yolo_annotator.core.detection import Detection
from yolo_annotator.core.label_classes import ClassRegistry
from yolo_annotator.dialogs.about_dialog import AboutDialog
from yolo_annotator.dialogs.export_dialog import ExportDialog
from yolo_annotator.dialogs.model_dialog import ModelDialog
from yolo_annotator.dialogs.settings_dialog import SettingsDialog
from yolo_annotator.main_window import MainWindow

OUT_DIR = os.path.join(ROOT, "docs", "telas")
CLASSES = ["pessoa", "carro", "cachorro", "placa"]


def _settle(app: QApplication, n: int = 8) -> None:
    """Processa eventos algumas vezes para o layout assentar."""
    for _ in range(n):
        app.processEvents()


def _demo_image(w: int = 860, h: int = 600) -> np.ndarray:
    """Cria uma imagem sintetica (ceu/chao + blocos) como cenario de exemplo."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Gradiente vertical: ceu (topo) -> chao (base).
    for y in range(h):
        t = y / h
        img[y, :, 0] = int(110 * (1 - t) + 70 * t)   # R
        img[y, :, 1] = int(160 * (1 - t) + 95 * t)    # G
        img[y, :, 2] = int(210 * (1 - t) + 70 * t)    # B
    # Faixa de "chao".
    img[int(h * 0.72):, :, :] = np.array([90, 110, 70], dtype=np.uint8)
    # Alguns blocos coloridos representando objetos.
    img[120:420, 60:240] = np.array([200, 120, 90], dtype=np.uint8)
    img[300:470, 360:640] = np.array([70, 90, 150], dtype=np.uint8)
    img[110:230, 690:820] = np.array([180, 180, 80], dtype=np.uint8)
    return img


def _demo_detections() -> list[Detection]:
    """Caixas de demonstracao sobre a imagem sintetica."""
    return [
        Detection(class_id=0, x1=58, y1=118, x2=242, y2=422, confidence=0.93),
        Detection(class_id=1, x1=356, y1=298, x2=644, y2=472, confidence=0.88),
        Detection(class_id=2, x1=688, y1=108, x2=822, y2=232, confidence=0.71),
    ]


def _apply_classes(win: MainWindow) -> None:
    """Define um conjunto de classes de exemplo nas duas telas."""
    reg = ClassRegistry(CLASSES)
    win.session.class_registry = reg
    for screen in (win.image_screen, win.video_screen):
        screen.class_panel.set_registry(reg)
        screen.canvas.set_class_registry(reg)


def _save(widget, app: QApplication, name: str) -> None:
    """Renderiza e salva o widget como PNG."""
    widget.show()
    _settle(app)
    path = os.path.join(OUT_DIR, name)
    widget.grab().save(path)
    print(f"  -> {os.path.relpath(path, ROOT)}")


def main() -> int:
    os.makedirs(OUT_DIR, exist_ok=True)
    app = create_app(["gerar_telas", "--smoke"])

    # Reforco: registra uma fonte real e a define como padrao, caso o
    # QT_QPA_FONTDIR nao tenha sido suficiente no modo offscreen.
    from PySide6.QtGui import QFont, QFontDatabase
    for ttf in (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"):
        if os.path.exists(ttf):
            fid = QFontDatabase.addApplicationFont(ttf)
            fams = QFontDatabase.applicationFontFamilies(fid)
            if fams:
                app.setFont(QFont(fams[0], 10))
                break

    win = MainWindow()
    win.resize(1320, 820)
    _apply_classes(win)
    win.show()
    _settle(app)

    print("Gerando capturas de tela em docs/telas/ ...")

    # 1) Tela inicial (boas-vindas)
    win.goto(0)
    _settle(app)
    _save(win, app, "01_tela_inicial.png")

    # 2) Tela de imagem com deteccoes e uma caixa selecionada (mostra alcas)
    img = _demo_image()
    win.session.current_image = img
    win.session.source_path = "exemplo_rua.jpg"
    win.image_screen.load_image(img, "exemplo_rua.jpg")
    win.image_screen.set_detections(_demo_detections())
    win.goto(1)
    _settle(app)
    win.image_screen.canvas.select_box(0)  # seleciona 1a caixa -> exibe alcas de edicao
    _settle(app)
    _save(win, app, "02_tela_imagem.png")

    # 3) Tela de video (modo demonstracao: quadros sinteticos)
    win.video.open("exemplo_video.mp4")  # caminho inexistente -> modo demo
    frame = win.video.current_frame()
    if frame is None:
        frame = _demo_image(640, 480)
    win.video_screen.set_frame(frame, win.video.current_index(), win.video.frame_count())
    win.video_screen.set_detections(_demo_detections()[:2])
    win.session.add_sample(frame, _demo_detections()[:2], "frame_0000")
    win.session.add_sample(frame, _demo_detections()[:1], "frame_0001")
    win.session.add_sample(frame, _demo_detections(), "frame_0002")
    win.video_screen.set_dataset_count(win.session.sample_count())
    win.goto(2)
    _settle(app)
    win.video_screen.canvas.select_box(0)
    _settle(app)
    _save(win, app, "03_tela_video.png")

    # 4) Dialogos
    _save(ModelDialog(win, model_path="modelos/yolov8n.onnx", conf=0.25, iou=0.45),
          app, "04_dialogo_modelo.png")
    _save(ExportDialog(win, default_dir="C:/datasets/dataset_yolo", sample_count=3,
                       class_names=CLASSES),
          app, "05_dialogo_exportar.png")
    _save(SettingsDialog(win, conf=0.25, iou=0.45), app, "06_dialogo_configuracoes.png")
    _save(AboutDialog(win), app, "07_dialogo_sobre.png")

    print("\nConcluido. Imagens salvas em:", os.path.relpath(OUT_DIR, ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
