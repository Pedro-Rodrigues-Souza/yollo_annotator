"""Caixa de deteccao editavel (arrastar, redimensionar por alcas, rotulo)."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetrics, QPen
from PySide6.QtWidgets import QGraphicsItem, QGraphicsRectItem

# Tamanho da alca de redimensionamento em pixels de item.
HANDLE = 8

# Altura do texto do rotulo, em pixels de cena.
LABEL_PX = 13

# Cursores por alca (alcas de canto/lateral).
_HANDLE_CURSORS = {
    "tl": Qt.SizeFDiagCursor,
    "tm": Qt.SizeVerCursor,
    "tr": Qt.SizeBDiagCursor,
    "ml": Qt.SizeHorCursor,
    "mr": Qt.SizeHorCursor,
    "bl": Qt.SizeBDiagCursor,
    "bm": Qt.SizeVerCursor,
    "br": Qt.SizeFDiagCursor,
}


class EditableBoxItem(QGraphicsRectItem):
    """Caixa arrastavel e redimensionavel por 8 alcas.

    Ao clicar fica selecionada e exibe as alcas. Mostra um rotulo
    (nome da classe + confianca) acima do canto superior esquerdo.
    """

    def __init__(
        self,
        rect: QRectF,
        class_id: int,
        class_name: str,
        color: QColor,
        confidence: float = 1.0,
        parent=None,
    ) -> None:
        super().__init__(rect, parent)
        self.class_id: int = int(class_id)
        self.class_name: str = str(class_name)
        self.color: QColor = QColor(color)
        self.confidence: float = float(confidence)

        # Callback opcional chamado quando a geometria muda.
        self.on_geometry_changed = None  # callable | None

        # Visibilidade do rotulo (controlavel pela UI).
        self.show_label: bool = True
        self.show_confidence: bool = True

        # Estado de redimensionamento.
        self._resizing: bool = False
        self._active_handle: str | None = None

        self.setFlags(
            QGraphicsItem.ItemIsMovable
            | QGraphicsItem.ItemIsSelectable
            | QGraphicsItem.ItemSendsGeometryChanges
        )
        self.setAcceptHoverEvents(True)

    # ------------------------------------------------------------------ #
    # Geometria / forma                                                   #
    # ------------------------------------------------------------------ #
    def boundingRect(self) -> QRectF:
        """Inclui margem das alcas, da caneta E da tag de rotulo.

        Incluir a area do rotulo e essencial: do contrario o Qt nao
        invalida/repinta a regiao do rotulo e restam artefatos na tela.
        """
        margin = HANDLE / 2.0 + 2.0
        rect = self.rect().adjusted(-margin, -margin, margin, margin)
        label = self._label_rect()
        if label is not None:
            rect = rect.united(label)
        return rect

    def shape(self):
        """Forma de interacao incluindo a area das alcas."""
        from PySide6.QtGui import QPainterPath

        path = QPainterPath()
        path.addRect(self.rect())
        for handle_rect in self._handle_rects().values():
            path.addRect(handle_rect)
        return path

    # ------------------------------------------------------------------ #
    # Desenho                                                             #
    # ------------------------------------------------------------------ #
    def paint(self, painter, option, widget=None) -> None:
        rect = self.rect()
        selected = self.isSelected()

        # Caneta da borda "cosmetica": espessura constante na tela,
        # independente do zoom, mantendo o contorno fino e limpo.
        pen = QPen(self.color)
        pen.setCosmetic(True)
        pen.setWidth(2)
        pen.setStyle(Qt.DashLine if selected else Qt.SolidLine)
        painter.setPen(pen)

        # Sem preenchimento quando nao selecionada (cenas densas ficam limpas);
        # leve preenchimento na caixa selecionada para destaca-la.
        if selected:
            fill = QColor(self.color)
            fill.setAlpha(55)
            painter.setBrush(QBrush(fill))
        else:
            painter.setBrush(Qt.NoBrush)
        painter.drawRect(rect)

        # Rotulo compacto (nome [+ conf%]) numa tag preenchida.
        if self.show_label:
            self._paint_label(painter)

        # Alcas (apenas quando selecionada).
        if selected:
            self._paint_handles(painter)

    # ------------------------------------------------------------------ #
    # Rotulo                                                              #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _label_font() -> QFont:
        """Fonte compacta do rotulo (tamanho em pixels de cena)."""
        font = QFont()
        font.setPixelSize(LABEL_PX)
        font.setBold(True)
        return font

    def _label_text(self) -> str:
        """Texto do rotulo: nome e, opcionalmente, a confianca."""
        # Caixas adicionadas manualmente (conf ~1.0) mostram so o nome.
        if self.show_confidence and self.confidence < 0.999:
            return f"{self.class_name} {int(round(self.confidence * 100))}%"
        return self.class_name

    def _label_rect(self) -> QRectF | None:
        """Retangulo da tag de rotulo em coords do item (None se oculto)."""
        if not self.show_label:
            return None
        metrics = QFontMetrics(self._label_font())
        text = self._label_text()
        tag_w = metrics.horizontalAdvance(text) + 8.0
        tag_h = metrics.height() + 2.0
        r = self.rect()
        tag_y = r.top() - tag_h
        if tag_y < 0:  # sem espaco acima -> desenha dentro do topo
            tag_y = r.top()
        return QRectF(r.left(), tag_y, tag_w, tag_h)

    def _paint_label(self, painter) -> None:
        """Desenha a tag de rotulo com texto branco."""
        tag = self._label_rect()
        if tag is None:
            return
        painter.setFont(self._label_font())
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(self.color))
        painter.drawRect(tag)
        painter.setPen(QPen(QColor(255, 255, 255)))
        painter.drawText(tag, Qt.AlignCenter, self._label_text())

    def _paint_handles(self, painter) -> None:
        """Desenha os 8 quadradinhos brancos com borda colorida."""
        pen = QPen(self.color)
        pen.setWidthF(1.5)
        pen.setStyle(Qt.SolidLine)
        painter.setPen(pen)
        painter.setBrush(QBrush(QColor(255, 255, 255)))
        for handle_rect in self._handle_rects().values():
            painter.drawRect(handle_rect)

    # ------------------------------------------------------------------ #
    # Alcas                                                               #
    # ------------------------------------------------------------------ #
    def _handle_rects(self) -> dict[str, QRectF]:
        """Retorna as 8 alcas (tl,tm,tr,ml,mr,bl,bm,br) relativas a rect()."""
        r = self.rect()
        h = HANDLE
        half = h / 2.0
        left = r.left()
        right = r.right()
        top = r.top()
        bottom = r.bottom()
        cx = r.center().x()
        cy = r.center().y()

        def hr(x: float, y: float) -> QRectF:
            return QRectF(x - half, y - half, h, h)

        return {
            "tl": hr(left, top),
            "tm": hr(cx, top),
            "tr": hr(right, top),
            "ml": hr(left, cy),
            "mr": hr(right, cy),
            "bl": hr(left, bottom),
            "bm": hr(cx, bottom),
            "br": hr(right, bottom),
        }

    def _handle_at(self, pos: QPointF) -> str | None:
        """Retorna a chave da alca sob a posicao (coords do item) ou None."""
        for key, handle_rect in self._handle_rects().items():
            if handle_rect.contains(pos):
                return key
        return None

    # ------------------------------------------------------------------ #
    # Eventos de mouse                                                    #
    # ------------------------------------------------------------------ #
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            handle = self._handle_at(event.pos())
            if handle is not None:
                self._resizing = True
                self._active_handle = handle
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._resizing and self._active_handle is not None:
            self.prepareGeometryChange()
            self._resize_to(event.pos())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        was_resizing = self._resizing
        self._resizing = False
        self._active_handle = None
        super().mouseReleaseEvent(event)
        if was_resizing:
            self._notify()

    def _resize_to(self, pos: QPointF) -> None:
        """Recalcula rect() conforme a alca ativa, impedindo inversao."""
        r = QRectF(self.rect())
        min_size = 5.0
        key = self._active_handle

        left = r.left()
        top = r.top()
        right = r.right()
        bottom = r.bottom()

        # Ajusta as bordas afetadas pela alca.
        if key in ("tl", "ml", "bl"):
            left = pos.x()
        if key in ("tr", "mr", "br"):
            right = pos.x()
        if key in ("tl", "tm", "tr"):
            top = pos.y()
        if key in ("bl", "bm", "br"):
            bottom = pos.y()

        # Impede inversao e garante tamanho minimo.
        if right - left < min_size:
            if key in ("tl", "ml", "bl"):
                left = right - min_size
            else:
                right = left + min_size
        if bottom - top < min_size:
            if key in ("tl", "tm", "tr"):
                top = bottom - min_size
            else:
                bottom = top + min_size

        self.setRect(QRectF(left, top, right - left, bottom - top))

    def hoverMoveEvent(self, event) -> None:
        """Ajusta o cursor conforme a alca sob o mouse."""
        handle = self._handle_at(event.pos())
        if handle is not None:
            self.setCursor(_HANDLE_CURSORS.get(handle, Qt.SizeAllCursor))
        else:
            self.setCursor(Qt.SizeAllCursor)
        super().hoverMoveEvent(event)

    # ------------------------------------------------------------------ #
    # Mudanca de estado                                                   #
    # ------------------------------------------------------------------ #
    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionHasChanged:
            self._notify()
        elif change == QGraphicsItem.ItemSelectedHasChanged:
            # Caixa selecionada vem para a frente: seu rotulo nunca fica oculto
            # por caixas sobrepostas.
            self.setZValue(1.0 if value else 0.0)
        return super().itemChange(change, value)

    # ------------------------------------------------------------------ #
    # API publica                                                         #
    # ------------------------------------------------------------------ #
    def set_class(self, class_id: int, class_name: str, color: QColor) -> None:
        """Atualiza a classe (id, nome e cor) da caixa."""
        self.prepareGeometryChange()  # nome muda a largura da tag
        self.class_id = int(class_id)
        self.class_name = str(class_name)
        self.color = QColor(color)
        self.update()

    def set_confidence(self, value: float) -> None:
        """Atualiza a confianca exibida no rotulo."""
        self.prepareGeometryChange()
        self.confidence = float(value)
        self.update()

    def set_label_visibility(self, show_label: bool, show_confidence: bool) -> None:
        """Controla a exibicao do rotulo e da confianca."""
        self.prepareGeometryChange()  # boundingRect depende do rotulo
        self.show_label = bool(show_label)
        self.show_confidence = bool(show_confidence)
        self.update()

    def scene_rect(self) -> QRectF:
        """Retangulo em coordenadas de cena (pixels da imagem)."""
        return self.mapRectToScene(self.rect())

    def _notify(self) -> None:
        """Dispara o callback de mudanca de geometria, se houver."""
        if callable(self.on_geometry_changed):
            self.on_geometry_changed(self)
