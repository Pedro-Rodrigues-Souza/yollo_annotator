"""Tela inicial de boas-vindas com as acoes principais."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpacerItem,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


class WelcomeScreen(QWidget):
    """Tela inicial: carregar modelo e escolher entre anotar imagem ou video."""

    loadModelRequested = Signal()
    openImageRequested = Signal()
    openVideoRequested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        """Monta o layout centralizado da tela."""
        root = QVBoxLayout(self)
        root.setContentsMargins(40, 40, 40, 40)
        root.setAlignment(Qt.AlignCenter)

        card = QFrame(self)
        card.setObjectName("welcomeCard")
        card.setMaximumWidth(640)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(48, 48, 48, 48)
        card_layout.setSpacing(16)
        card_layout.setAlignment(Qt.AlignCenter)

        # Titulo grande
        title = QLabel("YOLO Annotator", card)
        title.setObjectName("welcomeTitle")
        title.setAlignment(Qt.AlignCenter)

        # Subtitulo
        subtitle = QLabel("Anotacao de imagens para treino YOLOv8", card)
        subtitle.setObjectName("welcomeSubtitle")
        subtitle.setAlignment(Qt.AlignCenter)

        # Status do modelo
        self._status_label = QLabel("Nenhum modelo carregado", card)
        self._status_label.setObjectName("modelStatus")
        self._status_label.setAlignment(Qt.AlignCenter)
        self._status_label.setWordWrap(True)

        # Botoes principais
        btn_model = QPushButton("Carregar Modelo ONNX", card)
        btn_model.setObjectName("primaryButton")
        btn_model.setMinimumHeight(48)
        btn_model.clicked.connect(self.loadModelRequested.emit)

        btn_image = QPushButton("Anotar Imagem", card)
        btn_image.setMinimumHeight(48)
        btn_image.setToolTip(
            "Abra uma imagem para anotar. Use 'Inferir' com um modelo ONNX carregado."
        )
        btn_image.clicked.connect(self.openImageRequested.emit)

        btn_video = QPushButton("Anotar Video", card)
        btn_video.setMinimumHeight(48)
        btn_video.setToolTip(
            "Abra um video para anotar quadro a quadro e montar um dataset."
        )
        btn_video.clicked.connect(self.openVideoRequested.emit)

        hint = QLabel(
            "Dica: carregue um modelo ONNX para a deteccao automatica. "
            "As caixas podem ser ajustadas manualmente antes de salvar.",
            card,
        )
        hint.setObjectName("welcomeHint")
        hint.setAlignment(Qt.AlignCenter)
        hint.setWordWrap(True)

        card_layout.addWidget(title)
        card_layout.addWidget(subtitle)
        card_layout.addItem(QSpacerItem(0, 12, QSizePolicy.Minimum, QSizePolicy.Fixed))
        card_layout.addWidget(self._status_label)
        card_layout.addItem(QSpacerItem(0, 16, QSizePolicy.Minimum, QSizePolicy.Fixed))
        card_layout.addWidget(btn_model)
        card_layout.addWidget(btn_image)
        card_layout.addWidget(btn_video)
        card_layout.addItem(QSpacerItem(0, 8, QSizePolicy.Minimum, QSizePolicy.Fixed))
        card_layout.addWidget(hint)

        wrapper = QHBoxLayout()
        wrapper.addStretch(1)
        wrapper.addWidget(card)
        wrapper.addStretch(1)
        root.addLayout(wrapper)

    def set_model_status(self, text: str, loaded: bool) -> None:
        """Atualiza o texto/estilo do status do modelo."""
        self._status_label.setText(text)
        self._status_label.setProperty("loaded", "true" if loaded else "false")
        # Forca reaplicacao do estilo apos mudar a property dinamica.
        self._status_label.style().unpolish(self._status_label)
        self._status_label.style().polish(self._status_label)
