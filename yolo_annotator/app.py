"""Inicializacao da aplicacao Qt."""
from __future__ import annotations

import os
import sys

from PySide6.QtWidgets import QApplication

from yolo_annotator.main_window import MainWindow


def create_app(argv: list[str] | None = None) -> QApplication:
    """Cria a QApplication e aplica a folha de estilo (se existir)."""
    if argv is None:
        argv = sys.argv
    app = QApplication.instance()
    if app is None:
        app = QApplication(argv)
    app.setApplicationName("YOLO Annotator")
    app.setOrganizationName("YOLO Annotator")

    qss_path = os.path.join(os.path.dirname(__file__), "resources", "style.qss")
    if os.path.exists(qss_path):
        try:
            with open(qss_path, "r", encoding="utf-8") as fh:
                app.setStyleSheet(fh.read())
        except Exception:  # noqa: BLE001 - estilo e opcional
            pass
    return app


def run(argv: list[str] | None = None) -> int:
    """Cria app + janela. Com '--smoke', mostra sem entrar no event loop."""
    if argv is None:
        argv = sys.argv
    app = create_app(argv)
    window = MainWindow()

    if "--smoke" in argv:
        # Modo teste headless: exibe, processa eventos e sai sem bloquear.
        window.show()
        app.processEvents()
        return 0

    window.show()
    return app.exec()
