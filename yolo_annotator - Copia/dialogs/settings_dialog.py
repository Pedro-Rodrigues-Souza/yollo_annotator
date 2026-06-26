"""Dialogo de preferencias da aplicacao."""
from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QFormLayout,
    QDoubleSpinBox,
    QSpinBox,
    QCheckBox,
    QComboBox,
    QGroupBox,
    QDialogButtonBox,
)


class SettingsDialog(QDialog):
    """Preferencias: limiares padrao, espessura da caixa, rotulos e tema."""

    def __init__(self, parent=None, conf: float = 0.25, iou: float = 0.45) -> None:
        super().__init__(parent)
        self.setWindowTitle("Configuracoes")
        self.setMinimumWidth(420)

        layout = QVBoxLayout(self)

        # Grupo de limiares padrao de inferencia
        thresholds_box = QGroupBox("Limiares padrao", self)
        thresholds_form = QFormLayout(thresholds_box)

        self._conf_spin = QDoubleSpinBox(self)
        self._conf_spin.setRange(0.0, 1.0)
        self._conf_spin.setSingleStep(0.05)
        self._conf_spin.setDecimals(2)
        self._conf_spin.setValue(float(conf))
        thresholds_form.addRow("Confianca:", self._conf_spin)

        self._iou_spin = QDoubleSpinBox(self)
        self._iou_spin.setRange(0.0, 1.0)
        self._iou_spin.setSingleStep(0.05)
        self._iou_spin.setDecimals(2)
        self._iou_spin.setValue(float(iou))
        thresholds_form.addRow("IoU (NMS):", self._iou_spin)

        layout.addWidget(thresholds_box)

        # Grupo de aparencia das caixas e rotulos
        display_box = QGroupBox("Exibicao", self)
        display_form = QFormLayout(display_box)

        self._thickness_spin = QSpinBox(self)
        self._thickness_spin.setRange(1, 10)
        self._thickness_spin.setValue(2)
        display_form.addRow("Espessura da caixa:", self._thickness_spin)

        self._show_labels_check = QCheckBox("Mostrar rotulos", self)
        self._show_labels_check.setChecked(True)
        display_form.addRow(self._show_labels_check)

        self._show_conf_check = QCheckBox("Mostrar confianca", self)
        self._show_conf_check.setChecked(True)
        display_form.addRow(self._show_conf_check)

        self._theme_combo = QComboBox(self)
        self._theme_combo.addItems(["Escuro", "Claro"])
        display_form.addRow("Tema:", self._theme_combo)

        layout.addWidget(display_box)

        # Botoes OK / Cancelar
        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self
        )
        buttons.button(QDialogButtonBox.Ok).setText("OK")
        buttons.button(QDialogButtonBox.Cancel).setText("Cancelar")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def values(self) -> dict:
        """Retorna as preferencias escolhidas."""
        return {
            "conf": float(self._conf_spin.value()),
            "iou": float(self._iou_spin.value()),
            "box_thickness": int(self._thickness_spin.value()),
            "show_labels": self._show_labels_check.isChecked(),
            "show_confidence": self._show_conf_check.isChecked(),
            "theme": self._theme_combo.currentText(),
        }

    @staticmethod
    def get_settings(
        parent=None, conf: float = 0.25, iou: float = 0.45
    ) -> dict | None:
        """Executa o dialogo e retorna as preferencias ou None se cancelado."""
        dlg = SettingsDialog(parent, conf=conf, iou=iou)
        if dlg.exec() == QDialog.Accepted:
            return dlg.values()
        return None
