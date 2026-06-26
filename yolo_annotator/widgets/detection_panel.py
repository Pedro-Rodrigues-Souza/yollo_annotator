"""Painel lateral de deteccoes: lista as caixas anotadas no quadro atual."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from yolo_annotator.core.detection import Detection
from yolo_annotator.core.label_classes import ClassRegistry
from yolo_annotator.widgets.colors import class_color


class DetectionPanel(QWidget):
    """Painel que lista as deteccoes do quadro corrente em uma tabela."""

    detectionSelected = Signal(int)  # indice da deteccao
    deleteRequested = Signal(int)    # indice a remover

    _COLUNAS = ["#", "Classe", "Confianca"]

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        titulo = QLabel("Deteccoes")
        titulo.setObjectName("painelTitulo")
        font = titulo.font()
        font.setBold(True)
        font.setPointSize(font.pointSize() + 1)
        titulo.setFont(font)
        layout.addWidget(titulo)

        self._tabela = QTableWidget(0, len(self._COLUNAS))
        self._tabela.setHorizontalHeaderLabels(self._COLUNAS)
        self._tabela.verticalHeader().setVisible(False)
        self._tabela.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self._tabela.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self._tabela.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        cabecalho = self._tabela.horizontalHeader()
        cabecalho.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        cabecalho.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        cabecalho.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self._tabela.currentCellChanged.connect(self._on_cell_changed)
        layout.addWidget(self._tabela, 1)

        self._contador = QLabel("0 deteccoes")
        layout.addWidget(self._contador)

        self._btn_remover = QPushButton("Remover selecionada")
        self._btn_remover.clicked.connect(self._on_remove)
        self._btn_remover.setEnabled(False)
        layout.addWidget(self._btn_remover)

    # ------------------------------------------------------------------ #
    # API publica
    # ------------------------------------------------------------------ #
    def set_detections(
        self, dets: list[Detection], registry: ClassRegistry
    ) -> None:
        """Preenche a tabela com as deteccoes informadas."""
        self._tabela.blockSignals(True)
        self._tabela.setRowCount(0)
        for i, det in enumerate(dets):
            self._tabela.insertRow(i)

            item_indice = QTableWidgetItem(str(i + 1))
            item_indice.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            nome = registry.name(det.class_id)
            item_classe = QTableWidgetItem(nome)
            item_classe.setIcon(self._color_icon(class_color(det.class_id)))

            item_conf = QTableWidgetItem(f"{det.confidence * 100:.0f}%")
            item_conf.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            self._tabela.setItem(i, 0, item_indice)
            self._tabela.setItem(i, 1, item_classe)
            self._tabela.setItem(i, 2, item_conf)
        self._tabela.blockSignals(False)

        total = len(dets)
        self._contador.setText(
            "1 deteccao" if total == 1 else f"{total} deteccoes"
        )
        self._btn_remover.setEnabled(False)

    def select_row(self, index: int) -> None:
        """Seleciona a linha pelo indice da deteccao (sem reemitir sinais)."""
        self._tabela.blockSignals(True)
        if 0 <= index < self._tabela.rowCount():
            self._tabela.selectRow(index)
            self._btn_remover.setEnabled(True)
        else:
            self._tabela.clearSelection()
            self._tabela.setCurrentCell(-1, -1)
            self._btn_remover.setEnabled(False)
        self._tabela.blockSignals(False)

    def clear(self) -> None:
        """Limpa a tabela de deteccoes."""
        self._tabela.blockSignals(True)
        self._tabela.setRowCount(0)
        self._tabela.blockSignals(False)
        self._contador.setText("0 deteccoes")
        self._btn_remover.setEnabled(False)

    # ------------------------------------------------------------------ #
    # Internos
    # ------------------------------------------------------------------ #
    @staticmethod
    def _color_icon(color: QColor, size: int = 14) -> QIcon:
        """Cria um icone quadrado preenchido com a cor da classe."""
        pixmap = QPixmap(size, size)
        pixmap.fill(color)
        return QIcon(pixmap)

    def _on_cell_changed(self, row: int, _col: int, _prev_row: int, _prev_col: int) -> None:
        self._btn_remover.setEnabled(row >= 0)
        if row >= 0:
            self.detectionSelected.emit(row)

    def _on_remove(self) -> None:
        row = self._tabela.currentRow()
        if row >= 0:
            self.deleteRequested.emit(row)
