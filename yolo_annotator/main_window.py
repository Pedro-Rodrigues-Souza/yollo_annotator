"""Janela principal: orquestra telas, dialogos e logica da sessao."""
from __future__ import annotations

import os

import numpy as np
from PIL import Image
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QFileDialog,
    QMainWindow,
    QMessageBox,
    QStackedWidget,
)

from yolo_annotator.core.dataset_exporter import YoloDatasetExporter
from yolo_annotator.core.inference import InferenceError, YoloOnnxInference
from yolo_annotator.core.project_state import AnnotationSession
from yolo_annotator.core.video_source import VideoSource
from yolo_annotator.dialogs.about_dialog import AboutDialog
from yolo_annotator.dialogs.export_dialog import ExportDialog
from yolo_annotator.dialogs.model_dialog import ModelDialog
from yolo_annotator.dialogs.settings_dialog import SettingsDialog
from yolo_annotator.screens.image_screen import ImageScreen
from yolo_annotator.screens.video_screen import VideoScreen
from yolo_annotator.screens.welcome_screen import WelcomeScreen

# Indices das telas no QStackedWidget.
SCREEN_WELCOME = 0
SCREEN_IMAGE = 1
SCREEN_VIDEO = 2

# Filtros de arquivo para os dialogos.
IMAGE_FILTER = "Imagens (*.png *.jpg *.jpeg *.bmp *.gif *.webp);;Todos os arquivos (*)"
VIDEO_FILTER = "Videos (*.mp4 *.avi *.mov *.mkv *.webm);;Todos os arquivos (*)"


class MainWindow(QMainWindow):
    """Janela principal da aplicacao YOLO Annotator."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("YOLO Annotator - Anotacao YOLOv8")
        self.resize(1280, 800)

        # Estado e servicos (camada core, sem Qt).
        self.session = AnnotationSession()
        self.inference = YoloOnnxInference()
        self.video = VideoSource()

        # Preferencias de exibicao (usadas pelo dialogo de configuracoes).
        self._show_labels = True
        self._show_confidence = True

        # Telas empilhadas.
        self.stack = QStackedWidget(self)
        self.welcome_screen = WelcomeScreen()
        self.image_screen = ImageScreen(self.session)
        self.video_screen = VideoScreen(self.session)
        self.stack.addWidget(self.welcome_screen)   # 0
        self.stack.addWidget(self.image_screen)     # 1
        self.stack.addWidget(self.video_screen)     # 2
        self.setCentralWidget(self.stack)

        self._build_menu()
        self._connect_signals()

        self.statusBar().showMessage("Pronto. Carregue um modelo ONNX para comecar.")
        self.goto(SCREEN_WELCOME)

    # --------------------------------------------------------------- menu ---
    def _build_menu(self) -> None:
        """Cria a barra de menus."""
        menubar = self.menuBar()

        # Arquivo
        m_arquivo = menubar.addMenu("Arquivo")
        act_model = QAction("Carregar Modelo...", self)
        act_model.triggered.connect(self._load_model)
        act_open_img = QAction("Abrir Imagem...", self)
        act_open_img.triggered.connect(self._open_image)
        act_open_vid = QAction("Abrir Video...", self)
        act_open_vid.triggered.connect(self._open_video)
        act_quit = QAction("Sair", self)
        act_quit.setShortcut(QKeySequence.Quit)
        act_quit.triggered.connect(self.close)
        m_arquivo.addAction(act_model)
        m_arquivo.addSeparator()
        m_arquivo.addAction(act_open_img)
        m_arquivo.addAction(act_open_vid)
        m_arquivo.addSeparator()
        m_arquivo.addAction(act_quit)

        # Editar
        m_editar = menubar.addMenu("Editar")
        act_add = QAction("Adicionar Caixa", self)
        act_add.triggered.connect(self._add_box)
        act_del = QAction("Remover Caixa", self)
        act_del.triggered.connect(self._delete_box)
        m_editar.addAction(act_add)
        m_editar.addAction(act_del)

        # Ferramentas
        m_ferr = menubar.addMenu("Ferramentas")
        act_settings = QAction("Configuracoes...", self)
        act_settings.triggered.connect(self._show_settings)
        m_ferr.addAction(act_settings)

        # Ajuda
        m_ajuda = menubar.addMenu("Ajuda")
        act_about = QAction("Sobre...", self)
        act_about.triggered.connect(self._show_about)
        m_ajuda.addAction(act_about)

    def _connect_signals(self) -> None:
        """Conecta os sinais de todas as telas aos metodos da janela."""
        # Tela inicial
        self.welcome_screen.loadModelRequested.connect(self._load_model)
        self.welcome_screen.openImageRequested.connect(self._open_image)
        self.welcome_screen.openVideoRequested.connect(self._open_video)

        # Tela de imagem
        self.image_screen.backRequested.connect(lambda: self.goto(SCREEN_WELCOME))
        self.image_screen.openImageRequested.connect(self._open_image)
        self.image_screen.inferRequested.connect(self._infer_image)
        self.image_screen.addBoxRequested.connect(self._add_box)
        self.image_screen.deleteBoxRequested.connect(self._delete_box)
        self.image_screen.toggleDrawRequested.connect(self._toggle_draw)
        self.image_screen.saveRequested.connect(self._save_label)

        # Tela de video
        self.video_screen.backRequested.connect(lambda: self.goto(SCREEN_WELCOME))
        self.video_screen.openVideoRequested.connect(self._open_video)
        self.video_screen.inferRequested.connect(self._video_infer)
        self.video_screen.addBoxRequested.connect(self._add_box)
        self.video_screen.deleteBoxRequested.connect(self._delete_box)
        self.video_screen.toggleDrawRequested.connect(self._toggle_draw)
        self.video_screen.prevRequested.connect(self._video_prev)
        self.video_screen.nextRequested.connect(self._video_next)
        self.video_screen.validateFrameRequested.connect(self._validate_frame)
        self.video_screen.exportRequested.connect(self._export_dataset)

    # ----------------------------------------------------------- navegacao ---
    def goto(self, index: int) -> None:
        """Troca a tela exibida no QStackedWidget."""
        self.stack.setCurrentIndex(index)

    def _active_screen(self):
        """Retorna a tela atualmente ativa (imagem ou video) ou None."""
        idx = self.stack.currentIndex()
        if idx == SCREEN_IMAGE:
            return self.image_screen
        if idx == SCREEN_VIDEO:
            return self.video_screen
        return None

    # ------------------------------------------------------------- modelo ---
    def _load_model(self) -> None:
        """Abre o dialogo de modelo, carrega via inference e atualiza o estado."""
        values = ModelDialog.get_model(
            self,
            model_path=self.session.model_path,
            conf=self.session.conf_threshold,
            iou=self.session.iou_threshold,
        )
        if values is None:
            return

        self.session.conf_threshold = float(values.get("conf", 0.25))
        self.session.iou_threshold = float(values.get("iou", 0.45))
        self.inference.conf_threshold = self.session.conf_threshold
        self.inference.iou_threshold = self.session.iou_threshold

        path = values.get("model_path")
        if not path:
            QMessageBox.information(
                self, "Carregar Modelo", "Selecione um arquivo de modelo ONNX (.onnx)."
            )
            return

        # Tenta carregar; erros sao informados ao usuario.
        try:
            self.inference.load(path)
        except InferenceError as exc:
            self.session.model_path = None
            self.welcome_screen.set_model_status("Falha ao carregar o modelo.", False)
            self.statusBar().showMessage("Falha ao carregar o modelo.")
            QMessageBox.critical(self, "Erro ao carregar modelo", str(exc))
            return

        self.session.model_path = self.inference.model_path()

        # Atualiza registro de classes a partir do modelo.
        names = self.inference.class_names()
        if names:
            self.session.class_registry.set_names(names)
            self.image_screen.class_panel.set_registry(self.session.class_registry)
            self.video_screen.class_panel.set_registry(self.session.class_registry)
            self.image_screen.canvas.set_class_registry(self.session.class_registry)
            self.video_screen.canvas.set_class_registry(self.session.class_registry)

        nome = os.path.basename(self.session.model_path or path)
        n_classes = len(names)
        self.welcome_screen.set_model_status(
            f"Modelo carregado: {nome} ({n_classes} classe(s))", True
        )
        self.statusBar().showMessage(f"Modelo carregado: {nome}")

    # ------------------------------------------------------------- imagem ---
    def _open_image(self) -> None:
        """Abre um arquivo de imagem e exibe na tela de imagem."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Abrir Imagem", "", IMAGE_FILTER
        )
        if not path:
            return
        try:
            image = self._load_image_file(path)
        except Exception as exc:  # noqa: BLE001 - falha de leitura nao deve quebrar a UI
            QMessageBox.critical(self, "Erro", f"Nao foi possivel abrir a imagem:\n{exc}")
            return

        self.session.current_image = image
        self.session.source_path = path
        self.session.current_detections = []
        self.image_screen.load_image(image, path)
        self.goto(SCREEN_IMAGE)
        self.statusBar().showMessage(f"Imagem aberta: {os.path.basename(path)}")

    def _infer_image(self) -> None:
        """Roda a inferencia do modelo sobre a imagem atual da tela."""
        image = self.image_screen.current_image()
        if image is None:
            QMessageBox.information(self, "Inferir", "Abra uma imagem antes de inferir.")
            return
        if not self.inference.is_loaded():
            QMessageBox.information(
                self, "Inferir", "Carregue um modelo ONNX antes de inferir."
            )
            return
        try:
            dets = self.inference.infer(image)
        except InferenceError as exc:
            QMessageBox.critical(self, "Erro na inferencia", str(exc))
            return
        self.session.current_detections = dets
        self.image_screen.set_detections(dets)
        self.statusBar().showMessage(f"Inferencia concluida: {len(dets)} deteccao(oes).")

    def _save_label(self) -> None:
        """Exporta a imagem atual e suas deteccoes no formato YOLOv8."""
        image = self.image_screen.current_image()
        if image is None:
            QMessageBox.information(self, "Salvar", "Abra uma imagem antes de salvar.")
            return
        dets = self.image_screen.get_detections()

        default_dir = os.path.dirname(self.session.source_path or "") or os.getcwd()
        values = ExportDialog.get_options(
            self,
            default_dir=os.path.join(default_dir, "dataset_yolo"),
            sample_count=1,
            class_names=self.session.class_registry.names(),
        )
        if values is None:
            return
        out_dir = values.get("output_dir", "")
        if not out_dir:
            QMessageBox.warning(self, "Salvar", "Informe um diretorio de saida.")
            return

        try:
            exporter = YoloDatasetExporter(out_dir, self.session.class_registry.names())
            exporter.ensure_dirs()
            stem = None
            if self.session.source_path:
                stem = os.path.splitext(os.path.basename(self.session.source_path))[0]
            exporter.add_sample(image, dets, stem)
            exporter.finalize()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Erro", f"Falha ao exportar:\n{exc}")
            return

        QMessageBox.information(
            self,
            "Salvar Rotulo",
            f"Rotulo salvo com sucesso em:\n{out_dir}\n\n"
            f"Estrutura: images/, labels/, data.yaml",
        )
        self.statusBar().showMessage(f"Rotulo salvo em {out_dir}.")

    # -------------------------------------------------------------- video ---
    def _open_video(self) -> None:
        """Abre um arquivo de video e exibe o primeiro quadro."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Abrir Video", "", VIDEO_FILTER
        )
        if not path:
            return
        if not self.video.open(path):
            QMessageBox.critical(
                self, "Erro", self.video.last_error or "Nao foi possivel abrir o video."
            )
            return

        self.session.source_path = path
        self.goto(SCREEN_VIDEO)
        self._display_frame(self.video.current_frame())
        self.video_screen.set_dataset_count(self.session.sample_count())
        self.statusBar().showMessage(
            f"Video aberto: {os.path.basename(path)} ({self.video.frame_count()} quadros)."
        )

    def _display_frame(self, frame) -> None:
        """Exibe um quadro e, se houver modelo, roda a inferencia automaticamente."""
        if frame is None:
            return
        self.session.current_image = frame
        self.video_screen.set_frame(
            frame, self.video.current_index(), self.video.frame_count()
        )
        if self.inference.is_loaded():
            try:
                dets = self.inference.infer(frame)
            except InferenceError:
                dets = []
            self.session.current_detections = dets
            self.video_screen.set_detections(dets)
        else:
            self.session.current_detections = []

    def _show_current_frame(self) -> None:
        """Exibe o quadro atual do video na tela de video."""
        self._display_frame(self.video.current_frame())

    def _video_next(self) -> None:
        """Avanca um quadro do video."""
        frame = self.video.next()
        if frame is None:
            self.statusBar().showMessage("Ja esta no ultimo quadro.")
            return
        self._display_frame(frame)

    def _video_prev(self) -> None:
        """Retrocede um quadro do video."""
        frame = self.video.prev()
        if frame is None:
            self.statusBar().showMessage("Ja esta no primeiro quadro.")
            return
        self._display_frame(frame)

    def _video_infer(self) -> None:
        """Roda inferencia sobre o quadro atual do video."""
        image = self.video_screen.current_image()
        if image is None:
            QMessageBox.information(self, "Inferir", "Abra um video antes de inferir.")
            return
        if not self.inference.is_loaded():
            QMessageBox.information(
                self, "Inferir", "Carregue um modelo ONNX antes de inferir."
            )
            return
        try:
            dets = self.inference.infer(image)
        except InferenceError as exc:
            QMessageBox.critical(self, "Erro na inferencia", str(exc))
            return
        self.session.current_detections = dets
        self.video_screen.set_detections(dets)
        self.statusBar().showMessage(f"Inferencia concluida: {len(dets)} deteccao(oes).")

    def _validate_frame(self) -> None:
        """Adiciona o quadro atual e suas deteccoes ao buffer do dataset."""
        image = self.video_screen.current_image()
        if image is None:
            QMessageBox.information(self, "Validar", "Abra um video antes de validar.")
            return
        dets = self.video_screen.get_detections()
        name = f"frame_{self.video.current_index():04d}"
        self.session.add_sample(image, dets, name)
        self.video_screen.set_dataset_count(self.session.sample_count())
        self.statusBar().showMessage(
            f"Quadro adicionado ao dataset ({self.session.sample_count()} no total)."
        )

    def _export_dataset(self) -> None:
        """Exporta todos os quadros validados no formato YOLOv8."""
        count = self.session.sample_count()
        if count == 0:
            QMessageBox.information(
                self,
                "Salvar Dataset",
                "Nenhum quadro foi validado ainda. Use 'Validar Frame' para adicionar quadros.",
            )
            return

        default_dir = os.path.dirname(self.session.source_path or "") or os.getcwd()
        values = ExportDialog.get_options(
            self,
            default_dir=os.path.join(default_dir, "dataset_yolo"),
            sample_count=count,
            class_names=self.session.class_registry.names(),
        )
        if values is None:
            return
        out_dir = values.get("output_dir", "")
        if not out_dir:
            QMessageBox.warning(self, "Salvar Dataset", "Informe um diretorio de saida.")
            return

        try:
            exporter = YoloDatasetExporter(out_dir, self.session.class_registry.names())
            exporter.ensure_dirs()
            for sample in self.session.samples:
                exporter.add_sample(sample.image, sample.detections, None)
            exporter.finalize()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Erro", f"Falha ao exportar dataset:\n{exc}")
            return

        QMessageBox.information(
            self,
            "Salvar Dataset",
            f"Dataset com {count} imagem(ns) exportado em:\n{out_dir}",
        )
        self.statusBar().showMessage(f"Dataset exportado em {out_dir}.")

    # ----------------------------------------------------- acoes de edicao ---
    def _add_box(self) -> None:
        """Adiciona uma caixa na tela ativa."""
        screen = self._active_screen()
        if screen is None:
            return
        if screen.current_image() is None:
            QMessageBox.information(self, "Adicionar Caixa", "Carregue uma imagem/quadro antes.")
            return
        screen.canvas.add_box()

    def _delete_box(self) -> None:
        """Remove as caixas selecionadas na tela ativa."""
        screen = self._active_screen()
        if screen is None:
            return
        removed = screen.canvas.delete_selected()
        if removed == 0:
            self.statusBar().showMessage("Nenhuma caixa selecionada para remover.")

    def _toggle_draw(self, enabled: bool) -> None:
        """Liga/desliga o modo de desenho na tela ativa."""
        screen = self._active_screen()
        if screen is None:
            return
        screen.canvas.set_draw_mode(enabled)
        estado = "ligado" if enabled else "desligado"
        self.statusBar().showMessage(f"Modo desenho {estado}.")

    # ------------------------------------------------------------ dialogos ---
    def _show_settings(self) -> None:
        """Abre o dialogo de preferencias e aplica os valores."""
        dialog = SettingsDialog(
            self, conf=self.session.conf_threshold, iou=self.session.iou_threshold
        )
        if dialog.exec():
            values = dialog.values()
            self.session.conf_threshold = float(values.get("conf", self.session.conf_threshold))
            self.session.iou_threshold = float(values.get("iou", self.session.iou_threshold))
            self.inference.conf_threshold = self.session.conf_threshold
            self.inference.iou_threshold = self.session.iou_threshold
            self._show_labels = bool(values.get("show_labels", self._show_labels))
            self._show_confidence = bool(values.get("show_confidence", self._show_confidence))
            # Aplica a exibicao de rotulos nas duas telas e sincroniza os botoes.
            for screen in (self.image_screen, self.video_screen):
                screen.canvas.set_label_options(self._show_labels, self._show_confidence)
                screen.set_labels_checked(self._show_labels)
            self.statusBar().showMessage("Configuracoes aplicadas.")

    def _show_about(self) -> None:
        """Abre o dialogo Sobre."""
        AboutDialog(self).exec()

    # ----------------------------------------------------------- utilidades ---
    @staticmethod
    def _load_image_file(path: str) -> np.ndarray:
        """Carrega uma imagem de disco como numpy RGB uint8 (H, W, 3) via PIL."""
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            return np.asarray(rgb, dtype=np.uint8).copy()
