"""Canvas de anotacao: exibe a imagem e gerencia caixas editaveis."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QGraphicsScene, QGraphicsView

from yolo_annotator.core.detection import Detection
from yolo_annotator.core.label_classes import ClassRegistry
from yolo_annotator.widgets.bounding_box_item import EditableBoxItem
from yolo_annotator.widgets.colors import class_color
from yolo_annotator.widgets.qimage_utils import ndarray_to_qpixmap


class AnnotationCanvas(QGraphicsView):
    """Visualizacao da imagem com caixas de deteccao editaveis.

    Permite selecionar, mover e redimensionar caixas, alem de desenhar
    novas caixas por arrasto quando o modo desenho esta ativo.
    """

    detectionsChanged = Signal()
    boxSelected = Signal(int)  # indice em self._boxes ou -1

    def __init__(self, parent=None) -> None:
        super().__init__(parent)

        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHint(QPainter.Antialiasing)

        # Fundo cinza escuro.
        self.setBackgroundBrush(QColor(40, 40, 40))

        self._pixmap_item = None
        self._boxes: list[EditableBoxItem] = []
        self._image: np.ndarray | None = None
        self._registry: ClassRegistry = ClassRegistry()
        self._current_class_id: int = 0

        # Visibilidade dos rotulos (aplicada a todas as caixas).
        self._show_labels: bool = True
        self._show_confidence: bool = True

        # Modo desenho (arrasto cria nova caixa).
        self._draw_mode: bool = False
        self._drawing: bool = False
        self._draw_start = None
        self._rubber_item = None

        self.setMouseTracking(True)
        self._scene.selectionChanged.connect(self._on_selection_changed)

    # ------------------------------------------------------------------ #
    # Configuracao                                                        #
    # ------------------------------------------------------------------ #
    def set_class_registry(self, reg: ClassRegistry) -> None:
        """Define o registro de classes usado para nomes e cores."""
        self._registry = reg

    def set_current_class(self, class_id: int) -> None:
        """Define a classe ativa para novas caixas."""
        self._current_class_id = int(class_id)

    def set_draw_mode(self, enabled: bool) -> None:
        """Liga/desliga o modo desenho (cursor em cruz quando ligado)."""
        self._draw_mode = bool(enabled)
        if self._draw_mode:
            self.setCursor(Qt.CrossCursor)
        else:
            self.setCursor(Qt.ArrowCursor)

    def is_draw_mode(self) -> bool:
        """Retorna True se o modo desenho esta ativo."""
        return self._draw_mode

    def set_label_options(self, show_labels: bool, show_confidence: bool) -> None:
        """Define a exibicao de rotulos e confianca em todas as caixas."""
        self._show_labels = bool(show_labels)
        self._show_confidence = bool(show_confidence)
        for box in self._boxes:
            box.set_label_visibility(self._show_labels, self._show_confidence)

    def set_labels_visible(self, visible: bool) -> None:
        """Liga/desliga os rotulos, preservando a opcao de confianca."""
        self.set_label_options(bool(visible), self._show_confidence)

    def labels_visible(self) -> bool:
        """Retorna True se os rotulos estao visiveis."""
        return self._show_labels

    # ------------------------------------------------------------------ #
    # Imagem                                                              #
    # ------------------------------------------------------------------ #
    def set_image(self, image: np.ndarray) -> None:
        """Define a imagem de fundo (RGB uint8) e ajusta a cena."""
        self.clear_boxes()
        self._image = image

        pixmap = ndarray_to_qpixmap(image)
        if self._pixmap_item is None:
            self._pixmap_item = self._scene.addPixmap(pixmap)
            self._pixmap_item.setZValue(-1)
        else:
            self._pixmap_item.setPixmap(pixmap)
        self._pixmap_item.setPos(0, 0)

        h, w = self._image_size()
        self.setSceneRect(0, 0, w, h)
        self.fitInView(QRectF(0, 0, w, h), Qt.KeepAspectRatio)

    def has_image(self) -> bool:
        """Retorna True se ha imagem carregada."""
        return self._image is not None

    def image(self) -> np.ndarray | None:
        """Retorna a imagem atual (ou None)."""
        return self._image

    def _image_size(self) -> tuple[int, int]:
        """Retorna (altura, largura) da imagem atual, ou (0, 0)."""
        if self._image is None:
            return 0, 0
        return int(self._image.shape[0]), int(self._image.shape[1])

    # ------------------------------------------------------------------ #
    # Deteccoes / caixas                                                  #
    # ------------------------------------------------------------------ #
    def set_detections(self, dets: list[Detection]) -> None:
        """Substitui todas as caixas pelas deteccoes fornecidas."""
        self.clear_boxes()
        for det in dets:
            self._add_box_item(
                det.x1,
                det.y1,
                det.width,
                det.height,
                det.class_id,
                det.confidence,
            )
        self.detectionsChanged.emit()

    def add_box(self, class_id: int | None = None) -> None:
        """Cria uma caixa central (~30% da imagem) e a seleciona."""
        cid = self._current_class_id if class_id is None else int(class_id)
        h, w = self._image_size()
        if w <= 0 or h <= 0:
            w, h = 640, 640

        box_w = w * 0.3
        box_h = h * 0.3
        x = (w - box_w) / 2.0
        y = (h - box_h) / 2.0

        box = self._add_box_item(x, y, box_w, box_h, cid, 1.0)
        self._scene.clearSelection()
        box.setSelected(True)
        self.detectionsChanged.emit()

    def _add_box_item(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        class_id: int,
        confidence: float,
    ) -> EditableBoxItem:
        """Cria um EditableBoxItem, conecta o callback e adiciona a cena."""
        name = self._registry.name(class_id)
        color = class_color(class_id)
        box = EditableBoxItem(
            QRectF(0, 0, width, height),
            class_id,
            name,
            color,
            confidence,
        )
        box.setPos(x, y)
        box.set_label_visibility(self._show_labels, self._show_confidence)
        box.on_geometry_changed = lambda *_: self.detectionsChanged.emit()
        self._scene.addItem(box)
        self._boxes.append(box)
        return box

    def delete_selected(self) -> int:
        """Remove as caixas selecionadas. Retorna a quantidade removida."""
        selected = [b for b in self._boxes if b.isSelected()]
        for box in selected:
            self._scene.removeItem(box)
            self._boxes.remove(box)
        if selected:
            self.detectionsChanged.emit()
        return len(selected)

    def clear_boxes(self) -> None:
        """Remove todas as caixas da cena."""
        for box in self._boxes:
            self._scene.removeItem(box)
        self._boxes.clear()

    def get_detections(self) -> list[Detection]:
        """Constroi a lista de Detection a partir das caixas atuais."""
        h, w = self._image_size()
        dets: list[Detection] = []
        for box in self._boxes:
            r = box.scene_rect()
            det = Detection(
                box.class_id,
                r.left(),
                r.top(),
                r.right(),
                r.bottom(),
                box.confidence,
            )
            det.normalized()
            if w > 0 and h > 0:
                det = det.clamp(w, h)
            dets.append(det)
        return dets

    def box_count(self) -> int:
        """Numero de caixas no canvas."""
        return len(self._boxes)

    def select_box(self, index: int) -> None:
        """Seleciona a caixa pelo indice (ignora indices invalidos)."""
        if 0 <= index < len(self._boxes):
            self._scene.clearSelection()
            box = self._boxes[index]
            box.setSelected(True)
            self.ensureVisible(box)

    def _on_selection_changed(self) -> None:
        """Emite boxSelected com o indice da 1a caixa selecionada ou -1."""
        for i, box in enumerate(self._boxes):
            if box.isSelected():
                self.boxSelected.emit(i)
                return
        self.boxSelected.emit(-1)

    # ------------------------------------------------------------------ #
    # Interacao de mouse (desenho de novas caixas)                        #
    # ------------------------------------------------------------------ #
    def mousePressEvent(self, event) -> None:
        if self._draw_mode and event.button() == Qt.LeftButton and self.has_image():
            scene_pos = self.mapToScene(event.position().toPoint())
            item = self._scene.itemAt(scene_pos, self.transform())
            # Desenha somente em area vazia (ou sobre o pixmap de fundo).
            if item is None or item is self._pixmap_item:
                self._drawing = True
                self._draw_start = scene_pos
                self._rubber_item = self._scene.addRect(
                    QRectF(scene_pos, scene_pos)
                )
                color = class_color(self._current_class_id)
                from PySide6.QtGui import QBrush, QPen

                pen = QPen(color)
                pen.setWidthF(1.8)
                pen.setStyle(Qt.DashLine)
                self._rubber_item.setPen(pen)
                fill = QColor(color)
                fill.setAlpha(40)
                self._rubber_item.setBrush(QBrush(fill))
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drawing and self._rubber_item is not None:
            scene_pos = self.mapToScene(event.position().toPoint())
            rect = QRectF(self._draw_start, scene_pos).normalized()
            self._rubber_item.setRect(rect)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._drawing and self._rubber_item is not None:
            rect = self._rubber_item.rect().normalized()
            self._scene.removeItem(self._rubber_item)
            self._rubber_item = None
            self._drawing = False
            self._draw_start = None

            # So cria caixa se o arrasto tiver tamanho minimo.
            if rect.width() >= 5 and rect.height() >= 5:
                box = self._add_box_item(
                    rect.left(),
                    rect.top(),
                    rect.width(),
                    rect.height(),
                    self._current_class_id,
                    1.0,
                )
                self._scene.clearSelection()
                box.setSelected(True)
                self.detectionsChanged.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    # ------------------------------------------------------------------ #
    # Redimensionamento / zoom                                            #
    # ------------------------------------------------------------------ #
    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.has_image():
            h, w = self._image_size()
            self.fitInView(QRectF(0, 0, w, h), Qt.KeepAspectRatio)

    def wheelEvent(self, event) -> None:
        """Ctrl + scroll aplica zoom; caso contrario, comportamento padrao."""
        if event.modifiers() & Qt.ControlModifier:
            delta = event.angleDelta().y()
            factor = 1.15 if delta > 0 else 1 / 1.15
            self.scale(factor, factor)
            event.accept()
            return
        super().wheelEvent(event)
