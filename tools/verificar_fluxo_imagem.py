"""Verifica o fluxo completo da tela de imagem dentro do app (headless).

Simula: carregar modelo -> abrir imagem -> inferir -> obter deteccoes ->
exportar no formato YOLOv8 -> validar o arquivo de rotulo gerado.

Uso: python tools/verificar_fluxo_imagem.py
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
from PIL import Image

import verificar_inferencia as vi  # reusa o construtor do modelo de teste
from yolo_annotator.app import create_app
from yolo_annotator.core.dataset_exporter import YoloDatasetExporter
from yolo_annotator.main_window import MainWindow


def main() -> int:
    scratch = os.environ.get("TEMP", ROOT)
    model_path = os.path.join(scratch, "yolov8_signature_test.onnx")
    vi.build_test_model(model_path)

    # Imagem de teste 1280x720 salva em disco (fluxo real usa PIL para abrir).
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[:, :, 1] = 120
    img_path = os.path.join(scratch, "imagem_teste.png")
    Image.fromarray(img).save(img_path)

    app = create_app(["verificar", "--smoke"])  # noqa: F841 (mantem o app vivo)
    win = MainWindow()

    # 1) Carrega o modelo e propaga as classes (como faz o _load_model).
    win.inference.load(model_path)
    assert win.inference.is_loaded(), "modelo nao carregou no app"
    win.session.class_registry.set_names(win.inference.class_names())
    win.image_screen.class_panel.set_registry(win.session.class_registry)
    win.image_screen.canvas.set_class_registry(win.session.class_registry)
    print(f"OK  : modelo carregado no app ({len(win.inference.class_names())} classes)")

    # 2) Abre a imagem pelo mesmo caminho que a UI usa.
    loaded = win._load_image_file(img_path)
    win.session.current_image = loaded
    win.session.source_path = img_path
    win.image_screen.load_image(loaded, img_path)
    win.goto(1)
    assert win.image_screen.current_image() is not None, "imagem nao carregou na tela"
    print("OK  : imagem aberta na tela de anotacao")

    # 3) Inferencia real via o metodo da janela.
    win._infer_image()
    dets = win.image_screen.get_detections()
    assert len(dets) == 2, f"esperava 2 deteccoes, obtive {len(dets)}"
    print(f"OK  : inferencia no app retornou {len(dets)} deteccoes editaveis")

    # 4) Exporta no formato YOLOv8 e valida os arquivos.
    out_dir = os.path.join(scratch, "dataset_yolo_teste")
    exporter = YoloDatasetExporter(out_dir, win.session.class_registry.names())
    exporter.ensure_dirs()
    stem = exporter.add_sample(loaded, dets, "imagem_teste")
    yaml_path = exporter.finalize()

    img_dir = os.path.join(out_dir, "images")
    lbl_dir = os.path.join(out_dir, "labels")
    label_file = os.path.join(lbl_dir, f"{stem}.txt")
    assert os.path.isdir(img_dir) and os.path.isdir(lbl_dir), "estrutura images/labels ausente"
    assert os.path.exists(yaml_path), "data.yaml nao gerado"
    assert os.path.exists(label_file), "arquivo de rotulo nao gerado"

    # 5) Valida o conteudo do rotulo: 'class_id xc yc w h' normalizado 0..1.
    with open(label_file, "r", encoding="utf-8") as fh:
        lines = [ln.strip() for ln in fh if ln.strip()]
    assert len(lines) == 2, f"rotulo deveria ter 2 linhas, tem {len(lines)}"
    for ln in lines:
        parts = ln.split()
        assert len(parts) == 5, f"linha invalida: {ln}"
        cid = int(parts[0])
        coords = [float(x) for x in parts[1:]]
        assert 0 <= cid < len(win.session.class_registry.names())
        assert all(0.0 <= c <= 1.0 for c in coords), f"coords fora de 0..1: {ln}"
    print(f"OK  : dataset YOLOv8 exportado e validado em {out_dir}")
    print(f"      rotulo ({label_file}):")
    for ln in lines:
        print("        " + ln)

    print("\nFLUXO DE IMAGEM COMPLETO: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
