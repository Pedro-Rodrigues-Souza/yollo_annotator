"""Previa visual das caixas em uma cena densa (parecida com o caso do usuario).

Gera dois PNGs em docs/telas/: rotulos ligados e desligados, para conferir
a legibilidade em cenas com muitas caixas sobrepostas.

Uso: python tools/preview_caixas.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.name == "nt":
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np

from yolo_annotator.app import create_app
from yolo_annotator.core.detection import Detection
from yolo_annotator.core.label_classes import ClassRegistry
from yolo_annotator.main_window import MainWindow

OUT = os.path.join(ROOT, "docs", "telas")
CLASSES = ["b", "p", "r"]  # bola, player, robot (como no caso do usuario)


def settle(app, n=10):
    for _ in range(n):
        app.processEvents()


def scene_image(w=1180, h=720):
    """Fundo escuro com linhas, lembrando um campo visto de cima."""
    img = np.full((h, w, 3), 22, dtype=np.uint8)
    img[:, :, 1] = 26
    # linha central e circulo
    img[:, w // 2 - 2 : w // 2 + 2] = 90
    yy, xx = np.ogrid[:h, :w]
    ring = np.abs((xx - w / 2) ** 2 + (yy - h / 2) ** 2 - 95 ** 2) < 1400
    img[ring] = 90
    # borda do campo
    img[40:44, 60:w - 60] = 90
    img[h - 44:h - 40, 60:w - 60] = 90
    img[40:h - 40, 60:64] = 90
    img[40:h - 40, w - 64:w - 60] = 90
    return img


def dense_detections():
    """Pares robot(r)+player(p) sobrepostos em varias posicoes, mais bolas(b)."""
    centers = [
        (250, 300), (330, 470), (520, 250), (760, 330),
        (900, 470), (430, 560), (650, 520), (180, 470),
        (980, 300),
    ]
    dets = []
    rng_conf = [0.94, 0.91, 0.93, 0.88, 0.92, 0.9, 0.95, 0.89, 0.92]
    for (cx, cy), c in zip(centers, rng_conf):
        # robot (r = classe 2), verde
        dets.append(Detection(2, cx - 34, cy - 34, cx + 34, cy + 34, c))
        # player (p = classe 1), azul, levemente deslocado e menor
        dets.append(Detection(1, cx - 26, cy - 26, cx + 30, cy + 30, c - 0.01))
    # bola (b = classe 0)
    dets.append(Detection(0, 600, 360, 632, 392, 0.91))
    return dets


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    app = create_app(["preview"])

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
    reg = ClassRegistry(CLASSES)
    win.session.class_registry = reg
    win.image_screen.class_panel.set_registry(reg)
    win.image_screen.canvas.set_class_registry(reg)

    img = scene_image()
    win.image_screen.load_image(img, "cena_densa.png")
    win.image_screen.set_detections(dense_detections())
    win.goto(1)
    settle(app)
    win.image_screen.canvas.select_box(0)  # uma caixa selecionada (mostra alcas)
    settle(app)

    p1 = os.path.join(OUT, "08_caixas_rotulos_on.png")
    win.grab().save(p1)
    print("->", os.path.relpath(p1, ROOT), f"({win.image_screen.canvas.box_count()} caixas)")

    # Rotulos desligados (botao da barra de ferramentas).
    win.image_screen._btn_labels.setChecked(False)
    settle(app)
    p2 = os.path.join(OUT, "09_caixas_rotulos_off.png")
    win.grab().save(p2)
    print("->", os.path.relpath(p2, ROOT))

    return 0


if __name__ == "__main__":
    sys.exit(main())
