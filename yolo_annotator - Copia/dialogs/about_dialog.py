"""Dialogo "Sobre" com informacoes da aplicacao."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
)

APP_VERSION = "1.0.0"


class AboutDialog(QDialog):
    """Sobre o aplicativo: versao, pacotes utilizados e autor."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Sobre o YOLO Annotator")
        self.setMinimumWidth(460)

        layout = QVBoxLayout(self)

        # Titulo e versao
        title = QLabel("YOLO Annotator", self)
        title.setAlignment(Qt.AlignCenter)
        title_font = title.font()
        title_font.setPointSize(18)
        title_font.setBold(True)
        title.setFont(title_font)
        layout.addWidget(title)

        version = QLabel(f"Versao {APP_VERSION}", self)
        version.setAlignment(Qt.AlignCenter)
        layout.addWidget(version)

        # Descricao e creditos em PT-BR
        body = QLabel(self)
        body.setTextFormat(Qt.RichText)
        body.setWordWrap(True)
        body.setText(
            "<p>Ferramenta de anotacao de imagens e videos para treino de "
            "modelos <b>YOLOv8</b>. Permite carregar um modelo ONNX, executar "
            "inferencia, editar caixas delimitadoras manualmente e exportar o "
            "resultado no formato de dataset YOLOv8.</p>"
            "<p><b>Pacotes utilizados:</b></p>"
            "<ul>"
            "<li><b>PySide6</b> &mdash; interface grafica (Qt6).</li>"
            "<li><b>NumPy</b> &mdash; manipulacao das imagens como arrays.</li>"
            "<li><b>Pillow</b> &mdash; leitura e escrita de imagens.</li>"
            "<li><b>onnxruntime</b> &mdash; inferencia do modelo ONNX (opcional).</li>"
            "<li><b>OpenCV</b> &mdash; leitura de video quadro a quadro (opcional).</li>"
            "</ul>"
            "<p><i>Sem onnxruntime ou OpenCV, a aplicacao funciona em modo de "
            "demonstracao.</i></p>"
            "<p><b>Autor:</b> Projeto academico de Interacao Humano-Computador.</p>"
        )
        layout.addWidget(body)

        # Botao Fechar
        btn_layout = QHBoxLayout()
        btn_layout.addStretch(1)
        close_btn = QPushButton("Fechar", self)
        close_btn.clicked.connect(self.accept)
        btn_layout.addWidget(close_btn)
        layout.addLayout(btn_layout)
