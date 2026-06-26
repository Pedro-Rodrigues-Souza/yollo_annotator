"""Dialogo para selecionar o modelo ONNX e ajustar os limiares de inferencia."""
from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QFormLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QDoubleSpinBox,
    QFileDialog,
    QDialogButtonBox,
)


class ModelDialog(QDialog):
    """Selecionar arquivo .onnx e definir os limiares de confianca/IoU."""

    def __init__(
        self,
        parent=None,
        model_path: str | None = None,
        conf: float = 0.25,
        iou: float = 0.45,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Carregar Modelo ONNX")
        self.setMinimumWidth(460)

        layout = QVBoxLayout(self)

        # Texto de ajuda
        info = QLabel(
            "Selecione um modelo YOLOv8 no formato ONNX. "
            "Sem um modelo, a aplicacao funciona em modo de demonstracao."
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        # Linha com caminho do modelo + botao procurar
        path_layout = QHBoxLayout()
        self._path_edit = QLineEdit(self)
        self._path_edit.setPlaceholderText("Caminho do arquivo .onnx (opcional)")
        if model_path:
            self._path_edit.setText(model_path)
        browse_btn = QPushButton("Procurar...", self)
        browse_btn.clicked.connect(self._browse)
        path_layout.addWidget(self._path_edit)
        path_layout.addWidget(browse_btn)

        # Formulario com caminho e limiares
        form = QFormLayout()
        form.addRow("Modelo ONNX:", path_layout)

        self._conf_spin = QDoubleSpinBox(self)
        self._conf_spin.setRange(0.0, 1.0)
        self._conf_spin.setSingleStep(0.05)
        self._conf_spin.setDecimals(2)
        self._conf_spin.setValue(float(conf))
        form.addRow("Limiar de confianca:", self._conf_spin)

        self._iou_spin = QDoubleSpinBox(self)
        self._iou_spin.setRange(0.0, 1.0)
        self._iou_spin.setSingleStep(0.05)
        self._iou_spin.setDecimals(2)
        self._iou_spin.setValue(float(iou))
        form.addRow("Limiar de IoU (NMS):", self._iou_spin)

        layout.addLayout(form)

        # Botoes OK / Cancelar
        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self
        )
        buttons.button(QDialogButtonBox.Ok).setText("OK")
        buttons.button(QDialogButtonBox.Cancel).setText("Cancelar")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _browse(self) -> None:
        """Abre o seletor de arquivos para escolher o modelo ONNX."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Selecionar modelo ONNX",
            self._path_edit.text() or "",
            "Modelos ONNX (*.onnx);;Todos os arquivos (*)",
        )
        if path:
            self._path_edit.setText(path)

    def values(self) -> dict:
        """Retorna os valores escolhidos no dialogo."""
        text = self._path_edit.text().strip()
        return {
            "model_path": text or None,
            "conf": float(self._conf_spin.value()),
            "iou": float(self._iou_spin.value()),
        }

    @staticmethod
    def get_model(
        parent=None,
        model_path: str | None = None,
        conf: float = 0.25,
        iou: float = 0.45,
    ) -> dict | None:
        """Executa o dialogo e retorna os valores escolhidos ou None se cancelado."""
        dlg = ModelDialog(parent, model_path=model_path, conf=conf, iou=iou)
        if dlg.exec() == QDialog.Accepted:
            return dlg.values()
        return None
