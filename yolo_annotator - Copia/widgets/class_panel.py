"""Painel lateral de classes: lista, adiciona, renomeia e remove classes."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from yolo_annotator.core.label_classes import ClassRegistry
from yolo_annotator.widgets.colors import class_color


class ClassPanel(QWidget):
    """Painel para gerenciar as classes de anotacao."""

    classSelected = Signal(int)   # class_id ativo para novas caixas
    classesChanged = Signal()     # quando a lista de classes muda

    def __init__(self, registry: ClassRegistry, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._registry: ClassRegistry = registry

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        titulo = QLabel("Classes")
        titulo.setObjectName("painelTitulo")
        font = titulo.font()
        font.setBold(True)
        font.setPointSize(font.pointSize() + 1)
        titulo.setFont(font)
        layout.addWidget(titulo)

        self._lista = QListWidget()
        self._lista.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self._lista.currentRowChanged.connect(self._on_row_changed)
        layout.addWidget(self._lista, 1)

        botoes = QHBoxLayout()
        botoes.setSpacing(4)
        self._btn_add = QPushButton("Adicionar")
        self._btn_rename = QPushButton("Renomear")
        self._btn_remove = QPushButton("Remover")
        self._btn_add.clicked.connect(self._on_add)
        self._btn_rename.clicked.connect(self._on_rename)
        self._btn_remove.clicked.connect(self._on_remove)
        botoes.addWidget(self._btn_add)
        botoes.addWidget(self._btn_rename)
        botoes.addWidget(self._btn_remove)
        layout.addLayout(botoes)

        self.refresh()

    # ------------------------------------------------------------------ #
    # API publica
    # ------------------------------------------------------------------ #
    def refresh(self) -> None:
        """Recria os itens da lista a partir do registro de classes."""
        anterior = self._lista.currentRow()
        self._lista.blockSignals(True)
        self._lista.clear()
        for class_id, nome in enumerate(self._registry.names()):
            item = QListWidgetItem(self._color_icon(class_color(class_id)), nome)
            item.setData(Qt.ItemDataRole.UserRole, class_id)
            self._lista.addItem(item)
        self._lista.blockSignals(False)

        if self._lista.count() > 0:
            destino = anterior if 0 <= anterior < self._lista.count() else 0
            self._lista.setCurrentRow(destino)
        self._atualiza_botoes()

    def current_class_id(self) -> int:
        """Retorna o id da classe selecionada (0 se nada selecionado)."""
        item = self._lista.currentItem()
        if item is None:
            return 0
        valor = item.data(Qt.ItemDataRole.UserRole)
        return int(valor) if valor is not None else 0

    def set_registry(self, reg: ClassRegistry) -> None:
        """Troca o registro de classes exibido."""
        self._registry = reg
        self.refresh()

    # ------------------------------------------------------------------ #
    # Internos
    # ------------------------------------------------------------------ #
    @staticmethod
    def _color_icon(color: QColor, size: int = 14) -> QIcon:
        """Cria um icone quadrado preenchido com a cor da classe."""
        pixmap = QPixmap(size, size)
        pixmap.fill(color)
        return QIcon(pixmap)

    def _atualiza_botoes(self) -> None:
        """Habilita renomear/remover apenas com selecao e mais de uma classe."""
        tem_selecao = self._lista.currentItem() is not None
        self._btn_rename.setEnabled(tem_selecao)
        # Mantem ao menos uma classe no registro.
        self._btn_remove.setEnabled(tem_selecao and self._registry.count() > 1)

    def _on_row_changed(self, row: int) -> None:
        self._atualiza_botoes()
        if row >= 0:
            self.classSelected.emit(self.current_class_id())

    def _on_add(self) -> None:
        nome, ok = QInputDialog.getText(self, "Adicionar classe", "Nome da classe:")
        if not ok:
            return
        nome = nome.strip()
        if not nome:
            QMessageBox.warning(self, "Nome invalido", "Informe um nome valido.")
            return
        novo_id = self._registry.add(nome)
        self.refresh()
        self._selecionar_id(novo_id)
        self.classesChanged.emit()

    def _on_rename(self) -> None:
        class_id = self.current_class_id()
        if self._lista.currentItem() is None:
            return
        atual = self._registry.name(class_id)
        nome, ok = QInputDialog.getText(
            self, "Renomear classe", "Novo nome:", text=atual
        )
        if not ok:
            return
        nome = nome.strip()
        if not nome:
            QMessageBox.warning(self, "Nome invalido", "Informe um nome valido.")
            return
        nomes = self._registry.names()
        if 0 <= class_id < len(nomes):
            nomes[class_id] = nome
            self._registry.set_names(nomes)
            self.refresh()
            self._selecionar_id(class_id)
            self.classesChanged.emit()

    def _on_remove(self) -> None:
        class_id = self.current_class_id()
        if self._lista.currentItem() is None:
            return
        if self._registry.count() <= 1:
            QMessageBox.information(
                self, "Remover classe", "E necessario manter ao menos uma classe."
            )
            return
        nome = self._registry.name(class_id)
        resposta = QMessageBox.question(
            self,
            "Remover classe",
            f"Remover a classe '{nome}'?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if resposta != QMessageBox.StandardButton.Yes:
            return
        nomes = self._registry.names()
        if 0 <= class_id < len(nomes):
            nomes.pop(class_id)
            self._registry.set_names(nomes)
            self.refresh()
            self.classesChanged.emit()

    def _selecionar_id(self, class_id: int) -> None:
        """Seleciona o item cujo UserRole corresponde a class_id."""
        for row in range(self._lista.count()):
            item = self._lista.item(row)
            if int(item.data(Qt.ItemDataRole.UserRole)) == class_id:
                self._lista.setCurrentRow(row)
                return
