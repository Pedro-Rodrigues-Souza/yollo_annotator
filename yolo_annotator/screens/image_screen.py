"""Tela de anotacao de imagem estatica."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from yolo_annotator.core.detection import Detection
from yolo_annotator.core.project_state import AnnotationSession
from yolo_annotator.widgets.annotation_canvas import AnnotationCanvas
from yolo_annotator.widgets.class_panel import ClassPanel
from yolo_annotator.widgets.detection_panel import DetectionPanel


class ImageScreen(QWidget):
    """Tela com barra de ferramentas, canvas central e paineis laterais."""

    backRequested = Signal()
    saveRequested = Signal()
    openImageRequested = Signal()
    inferRequested = Signal()
    addBoxRequested = Signal()
    toggleDrawRequested = Signal(bool)
    deleteBoxRequested = Signal()

    def __init__(self, session: AnnotationSession, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._session = session
        self._build_ui()
        self._wire()

    # ----------------------------------------------------------------- UI ---
    def _build_ui(self) -> None:
        """Monta toolbar superior, canvas e paineis laterais."""
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # Barra de ferramentas superior
        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)

        self._btn_open = QPushButton("Abrir Imagem")
        self._btn_infer = QPushButton("Inferir")
        self._btn_add = QPushButton("Adicionar Caixa")
        self._btn_draw = QPushButton("Modo Desenho")
        self._btn_draw.setCheckable(True)
        self._btn_delete = QPushButton("Remover Caixa")
        self._btn_labels = QPushButton("Rotulos")
        self._btn_labels.setCheckable(True)
        self._btn_labels.setChecked(True)
        self._btn_labels.setToolTip("Mostrar/ocultar os rotulos das caixas.")
        self._btn_save = QPushButton("Salvar Rotulo (YOLO)")
        self._btn_back = QPushButton("Voltar")

        for btn in (
            self._btn_open,
            self._btn_infer,
            self._btn_add,
            self._btn_draw,
            self._btn_delete,
            self._btn_labels,
            self._btn_save,
        ):
            toolbar.addWidget(btn)
        toolbar.addStretch(1)
        toolbar.addWidget(self._btn_back)
        root.addLayout(toolbar)

        # Splitter principal: canvas | paineis
        splitter = QSplitter(Qt.Horizontal, self)

        self.canvas = AnnotationCanvas(splitter)
        self.canvas.set_class_registry(self._session.class_registry)

        # Paineis laterais (classes em cima, deteccoes embaixo)
        side = QSplitter(Qt.Vertical, splitter)
        self.class_panel = ClassPanel(self._session.class_registry, side)
        self.detection_panel = DetectionPanel(side)
        side.addWidget(self.class_panel)
        side.addWidget(self.detection_panel)
        side.setStretchFactor(0, 1)
        side.setStretchFactor(1, 1)

        splitter.addWidget(self.canvas)
        splitter.addWidget(side)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([900, 300])
        root.addWidget(splitter, 1)

        # Barra de status local
        self._status = QLabel("Pronto.")
        self._status.setObjectName("localStatus")
        root.addWidget(self._status)

    def _wire(self) -> None:
        """Conecta sinais internos e propaga sinais externos."""
        # Toolbar -> sinais externos
        self._btn_open.clicked.connect(self.openImageRequested.emit)
        self._btn_infer.clicked.connect(self.inferRequested.emit)
        self._btn_add.clicked.connect(self.addBoxRequested.emit)
        self._btn_draw.toggled.connect(self._on_toggle_draw)
        self._btn_delete.clicked.connect(self.deleteBoxRequested.emit)
        self._btn_labels.toggled.connect(self.canvas.set_labels_visible)
        self._btn_save.clicked.connect(self.saveRequested.emit)
        self._btn_back.clicked.connect(self.backRequested.emit)

        # Painel de classes -> canvas
        self.class_panel.classSelected.connect(self.canvas.set_current_class)
        self.class_panel.classesChanged.connect(self._on_classes_changed)

        # Canvas -> painel de deteccoes / contador
        self.canvas.detectionsChanged.connect(self._refresh_detection_panel)
        self.canvas.boxSelected.connect(self.detection_panel.select_row)

        # Painel de deteccoes -> canvas
        self.detection_panel.detectionSelected.connect(self.canvas.select_box)
        self.detection_panel.deleteRequested.connect(self._on_delete_requested)

    # ------------------------------------------------------------- slots ---
    def _on_toggle_draw(self, enabled: bool) -> None:
        """Liga/desliga o modo de desenho no canvas e emite o sinal."""
        self.canvas.set_draw_mode(enabled)
        self.toggleDrawRequested.emit(enabled)

    def _on_classes_changed(self) -> None:
        """Reaplica o registro de classes e atualiza o painel de deteccoes."""
        self.canvas.set_class_registry(self._session.class_registry)
        self._refresh_detection_panel()

    def _on_delete_requested(self, index: int) -> None:
        """Remove a caixa selecionada a partir do painel de deteccoes."""
        self.canvas.select_box(index)
        self.canvas.delete_selected()

    def _refresh_detection_panel(self) -> None:
        """Sincroniza painel de deteccoes e status com o estado do canvas."""
        dets = self.canvas.get_detections()
        self.detection_panel.set_detections(dets, self._session.class_registry)
        self._status.setText(f"Deteccoes: {len(dets)}")

    # --------------------------------------------------------------- API ---
    def load_image(self, image: np.ndarray, path: str | None) -> None:
        """Carrega uma imagem no canvas e limpa as deteccoes anteriores."""
        self.canvas.set_image(image)
        self.canvas.clear_boxes()
        self._refresh_detection_panel()
        nome = path if path else "imagem em memoria"
        self._status.setText(f"Imagem carregada: {nome}")

    def set_detections(self, dets: list[Detection]) -> None:
        """Define as deteccoes exibidas no canvas."""
        self.canvas.set_detections(dets)
        self._refresh_detection_panel()

    def get_detections(self) -> list[Detection]:
        """Retorna as deteccoes atuais (coords em pixels da imagem)."""
        return self.canvas.get_detections()

    def current_image(self) -> np.ndarray | None:
        """Retorna a imagem atualmente carregada no canvas."""
        return self.canvas.image()

    def set_draw_mode(self, enabled: bool) -> None:
        """Sincroniza o botao de modo desenho com o estado externo."""
        self._btn_draw.setChecked(enabled)

    def set_labels_checked(self, checked: bool) -> None:
        """Sincroniza o botao 'Rotulos' com o estado externo (sem reemitir)."""
        self._btn_labels.blockSignals(True)
        self._btn_labels.setChecked(checked)
        self._btn_labels.blockSignals(False)
