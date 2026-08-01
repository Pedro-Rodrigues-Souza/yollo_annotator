"""Tela de anotacao de video quadro a quadro."""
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


class VideoScreen(QWidget):
    """Tela de video: navegacao por frame e montagem de dataset."""

    openVideoRequested = Signal()
    inferRequested = Signal()
    addBoxRequested = Signal()
    toggleDrawRequested = Signal(bool)
    deleteBoxRequested = Signal()
    prevRequested = Signal()
    nextRequested = Signal()
    validateFrameRequested = Signal()
    exportRequested = Signal()
    backRequested = Signal()

    def __init__(self, session: AnnotationSession, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._session = session
        self._build_ui()
        self._wire()

    # ----------------------------------------------------------------- UI ---
    def _build_ui(self) -> None:
        """Monta toolbar, canvas, barra de navegacao e paineis laterais."""
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # Barra de ferramentas superior
        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)
        self._btn_open = QPushButton("Abrir Video")
        self._btn_infer = QPushButton("Inferir")
        self._btn_add = QPushButton("Adicionar Caixa")
        self._btn_draw = QPushButton("Modo Desenho")
        self._btn_draw.setCheckable(True)
        self._btn_delete = QPushButton("Remover Caixa")
        self._btn_labels = QPushButton("Rotulos")
        self._btn_labels.setCheckable(True)
        self._btn_labels.setChecked(True)
        self._btn_labels.setToolTip("Mostrar/ocultar os rotulos das caixas.")
        self._btn_back = QPushButton("Voltar")
        for btn in (
            self._btn_open,
            self._btn_infer,
            self._btn_add,
            self._btn_draw,
            self._btn_delete,
            self._btn_labels,
        ):
            toolbar.addWidget(btn)
        toolbar.addStretch(1)
        toolbar.addWidget(self._btn_back)
        root.addLayout(toolbar)

        # Splitter: canvas | paineis
        splitter = QSplitter(Qt.Horizontal, self)
        self.canvas = AnnotationCanvas(splitter)
        self.canvas.set_class_registry(self._session.class_registry)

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

        # Barra inferior de navegacao
        nav = QHBoxLayout()
        nav.setSpacing(8)
        self._btn_prev = QPushButton("<< Anterior")
        self._frame_label = QLabel("Frame 0 / 0")
        self._frame_label.setObjectName("frameLabel")
        self._btn_next = QPushButton("Proximo >>")
        self._btn_validate = QPushButton("Validar Frame (adicionar ao dataset)")
        self._dataset_label = QLabel("Imagens no dataset: 0")
        self._dataset_label.setObjectName("datasetLabel")
        self._btn_export = QPushButton("Salvar Dataset")
        self._btn_export.setObjectName("primaryButton")

        nav.addWidget(self._btn_prev)
        nav.addWidget(self._frame_label)
        nav.addWidget(self._btn_next)
        nav.addStretch(1)
        nav.addWidget(self._btn_validate)
        nav.addWidget(self._dataset_label)
        nav.addWidget(self._btn_export)
        root.addLayout(nav)

    def _wire(self) -> None:
        """Conecta sinais internos e propaga sinais externos."""
        # Toolbar
        self._btn_open.clicked.connect(self.openVideoRequested.emit)
        self._btn_infer.clicked.connect(self.inferRequested.emit)
        self._btn_add.clicked.connect(self.addBoxRequested.emit)
        self._btn_draw.toggled.connect(self._on_toggle_draw)
        self._btn_delete.clicked.connect(self.deleteBoxRequested.emit)
        self._btn_labels.toggled.connect(self.canvas.set_labels_visible)
        self._btn_back.clicked.connect(self.backRequested.emit)

        # Navegacao
        self._btn_prev.clicked.connect(self.prevRequested.emit)
        self._btn_next.clicked.connect(self.nextRequested.emit)
        self._btn_validate.clicked.connect(self.validateFrameRequested.emit)
        self._btn_export.clicked.connect(self.exportRequested.emit)

        # Painel de classes -> canvas
        self.class_panel.classSelected.connect(self.canvas.set_current_class)
        self.class_panel.classesChanged.connect(self._on_classes_changed)

        # Canvas -> painel de deteccoes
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
        """Sincroniza o painel de deteccoes com o estado do canvas."""
        dets = self.canvas.get_detections()
        self.detection_panel.set_detections(dets, self._session.class_registry)

    # --------------------------------------------------------------- API ---
    def set_frame(self, image: np.ndarray, index: int, total: int) -> None:
        """Exibe um quadro do video no canvas e atualiza o rotulo de posicao."""
        self.canvas.set_image(image)
        self.canvas.clear_boxes()
        self._refresh_detection_panel()
        # Exibe posicao 1-baseada para o usuario.
        self._frame_label.setText(f"Frame {index + 1} / {total}")

    def set_dataset_count(self, k: int) -> None:
        """Atualiza o contador de imagens acumuladas no dataset."""
        self._dataset_label.setText(f"Imagens no dataset: {k}")

    def set_detections(self, dets: list[Detection]) -> None:
        """Define as deteccoes exibidas no canvas."""
        self.canvas.set_detections(dets)
        self._refresh_detection_panel()

    def get_detections(self) -> list[Detection]:
        """Retorna as deteccoes atuais (coords em pixels da imagem)."""
        return self.canvas.get_detections()

    def current_image(self) -> np.ndarray | None:
        """Retorna o quadro atualmente carregado no canvas."""
        return self.canvas.image()

    def set_draw_mode(self, enabled: bool) -> None:
        """Sincroniza o botao de modo desenho com o estado externo."""
        self._btn_draw.setChecked(enabled)

    def set_labels_checked(self, checked: bool) -> None:
        """Sincroniza o botao 'Rotulos' com o estado externo (sem reemitir)."""
        self._btn_labels.blockSignals(True)
        self._btn_labels.setChecked(checked)
        self._btn_labels.blockSignals(False)
