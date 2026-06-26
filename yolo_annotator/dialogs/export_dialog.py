"""Dialogo para configurar a exportacao do dataset no formato YOLOv8."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QFormLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QListWidget,
    QGroupBox,
    QFileDialog,
    QDialogButtonBox,
)


class ExportDialog(QDialog):
    """Configurar exportacao do dataset YOLOv8 (images/, labels/, data.yaml)."""

    def __init__(
        self,
        parent=None,
        default_dir: str = "",
        sample_count: int = 1,
        class_names: list[str] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Exportar Dataset YOLOv8")
        self.setMinimumWidth(480)

        names = list(class_names) if class_names else ["objeto"]

        layout = QVBoxLayout(self)

        # Diretorio de saida + botao procurar
        dir_layout = QHBoxLayout()
        self._dir_edit = QLineEdit(self)
        self._dir_edit.setPlaceholderText("Pasta de destino do dataset")
        if default_dir:
            self._dir_edit.setText(default_dir)
        browse_btn = QPushButton("Procurar...", self)
        browse_btn.clicked.connect(self._browse)
        dir_layout.addWidget(self._dir_edit)
        dir_layout.addWidget(browse_btn)

        form = QFormLayout()
        form.addRow("Diretorio de saida:", dir_layout)
        layout.addLayout(form)

        # Quantidade de imagens a salvar
        plural = "imagem" if sample_count == 1 else "imagens"
        self._count_label = QLabel(
            f"Serao salvas {sample_count} {plural} no dataset."
        )
        layout.addWidget(self._count_label)

        # Pre-visualizacao da estrutura de pastas gerada
        structure_box = QGroupBox("Estrutura gerada", self)
        structure_layout = QVBoxLayout(structure_box)
        structure_label = QLabel(
            "<pre>"
            "&lt;saida&gt;/\n"
            "  images/   (arquivos .jpg)\n"
            "  labels/   (arquivos .txt no formato YOLO)\n"
            "  data.yaml (configuracao do dataset)"
            "</pre>"
        )
        structure_layout.addWidget(structure_label)
        layout.addWidget(structure_box)

        # Lista de classes (somente leitura)
        classes_box = QGroupBox("Classes", self)
        classes_layout = QVBoxLayout(classes_box)
        self._classes_list = QListWidget(self)
        self._classes_list.addItems(names)
        self._classes_list.setSelectionMode(QListWidget.NoSelection)
        self._classes_list.setFocusPolicy(Qt.NoFocus)
        self._classes_list.setMaximumHeight(120)
        classes_layout.addWidget(self._classes_list)
        layout.addWidget(classes_box)

        # Botoes OK / Cancelar
        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self
        )
        buttons.button(QDialogButtonBox.Ok).setText("Exportar")
        buttons.button(QDialogButtonBox.Cancel).setText("Cancelar")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _browse(self) -> None:
        """Abre o seletor de pasta de destino."""
        path = QFileDialog.getExistingDirectory(
            self,
            "Selecionar pasta de destino",
            self._dir_edit.text() or "",
        )
        if path:
            self._dir_edit.setText(path)

    def values(self) -> dict:
        """Retorna o diretorio de saida escolhido."""
        return {"output_dir": self._dir_edit.text().strip()}

    @staticmethod
    def get_options(
        parent=None,
        default_dir: str = "",
        sample_count: int = 1,
        class_names: list[str] | None = None,
    ) -> dict | None:
        """Executa o dialogo e retorna as opcoes ou None se cancelado."""
        dlg = ExportDialog(
            parent,
            default_dir=default_dir,
            sample_count=sample_count,
            class_names=class_names,
        )
        if dlg.exec() == QDialog.Accepted:
            return dlg.values()
        return None
