"""Inferencia YOLOv8 via ONNX Runtime.

Carrega um modelo YOLOv8 exportado em ONNX e executa deteccao sobre imagens
RGB. Sem um modelo carregado a inferencia nao e possivel: os metodos sinalizam
o erro de forma explicita (sem dados sinteticos), para que a interface possa
informar o usuario corretamente.
"""
from __future__ import annotations

import ast

import numpy as np

from yolo_annotator.core.detection import Detection

# onnxruntime e obrigatorio para a inferencia real.
try:
    import onnxruntime as ort  # type: ignore

    HAS_ORT = True
except Exception:  # pragma: no cover - depende do ambiente
    ort = None  # type: ignore
    HAS_ORT = False

# OpenCV e opcional; quando ausente, usamos o Pillow para redimensionar.
try:
    import cv2  # type: ignore

    HAS_CV2 = True
except Exception:  # pragma: no cover - depende do ambiente
    cv2 = None  # type: ignore
    HAS_CV2 = False


class InferenceError(RuntimeError):
    """Erro de inferencia/carga de modelo, com mensagem amigavel em PT-BR."""


class YoloOnnxInference:
    """Carrega um modelo ONNX YOLOv8 e executa deteccao em imagens RGB."""

    def __init__(
        self,
        model_path: str | None = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
    ) -> None:
        self.conf_threshold: float = float(conf_threshold)
        self.iou_threshold: float = float(iou_threshold)
        self._model_path: str | None = None
        self._session = None  # ort.InferenceSession quando carregado
        self._input_name: str | None = None
        self._input_size: int = 640
        self._class_names: list[str] = []
        if model_path:
            self.load(model_path)

    # ------------------------------------------------------------------ estado
    def is_loaded(self) -> bool:
        """True se ha uma sessao ONNX carregada e pronta para inferir."""
        return self._session is not None

    def model_path(self) -> str | None:
        """Caminho do modelo carregado (None se nenhum)."""
        return self._model_path

    def input_size(self) -> int:
        """Lado do quadrado de entrada do modelo (ex.: 640)."""
        return self._input_size

    def class_names(self) -> list[str]:
        """Nomes das classes do modelo carregado (vazio se nenhum)."""
        return list(self._class_names)

    # ------------------------------------------------------------------ carga
    def load(self, model_path: str) -> bool:
        """Carrega o modelo ONNX. Levanta InferenceError em caso de falha.

        Retorna True quando a sessao e criada com sucesso.
        """
        if not HAS_ORT:
            raise InferenceError(
                "O pacote 'onnxruntime' nao esta instalado. "
                "Instale com: pip install onnxruntime"
            )
        if not model_path:
            raise InferenceError("Nenhum caminho de modelo informado.")

        # Reseta o estado antes de tentar carregar.
        self._session = None
        self._input_name = None
        self._class_names = []
        self._model_path = None

        try:
            session = ort.InferenceSession(
                model_path, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:  # arquivo invalido, corrompido, etc.
            raise InferenceError(
                f"Nao foi possivel carregar o modelo ONNX:\n{exc}"
            ) from exc

        inputs = session.get_inputs()
        if not inputs:
            raise InferenceError("O modelo ONNX nao possui entradas declaradas.")

        self._input_name = inputs[0].name
        shape = inputs[0].shape
        # Espera-se [1, 3, H, W]; usa H quando for um inteiro fixo.
        if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0:
            self._input_size = int(shape[2])

        self._session = session
        self._model_path = model_path
        self._class_names = self._resolve_class_names(session)
        return True

    def _resolve_class_names(self, session) -> list[str]:
        """Le os nomes de classe do metadata; senao deduz nc por uma execucao seca."""
        names = self._read_metadata_names(session)
        if names:
            return names
        # Sem metadata: descobre o numero de classes (nc) executando uma vez.
        try:
            size = self._input_size
            dummy = np.zeros((1, 3, size, size), dtype=np.float32)
            out = np.asarray(session.run(None, {self._input_name: dummy})[0])
            if out.ndim == 3:
                out = out[0]
            feat = min(out.shape)  # (4+nc) e a menor dimensao (ex.: 84 vs 8400)
            nc = int(feat) - 4
            if nc > 0:
                return [f"classe_{i}" for i in range(nc)]
        except Exception:
            pass
        return ["objeto"]

    @staticmethod
    def _read_metadata_names(session) -> list[str]:
        """Le os nomes de classe do metadata do modelo, se existir."""
        try:
            meta = session.get_modelmeta()
            raw = meta.custom_metadata_map.get("names", "")
            if not raw:
                return []
            # Formato comum do YOLOv8: "{0: 'pessoa', 1: 'carro'}".
            parsed = ast.literal_eval(raw)
            if isinstance(parsed, dict):
                ordered = [parsed[k] for k in sorted(parsed.keys())]
                return [str(n) for n in ordered]
            if isinstance(parsed, (list, tuple)):
                return [str(n) for n in parsed]
        except Exception:
            pass
        return []

    # ------------------------------------------------------------- inferencia
    def infer(self, image: np.ndarray) -> list[Detection]:
        """Executa a deteccao na imagem (RGB uint8 HxWx3).

        Levanta InferenceError se nao houver modelo carregado ou se a execucao
        falhar. Retorna a lista de deteccoes (em pixels da imagem original).
        """
        if self._session is None:
            raise InferenceError(
                "Nenhum modelo carregado. Carregue um modelo ONNX antes de inferir."
            )
        if image is None or image.size == 0:
            return []

        try:
            tensor, scale, pad_x, pad_y = self._preprocess(image)
            outputs = self._session.run(None, {self._input_name: tensor})
        except Exception as exc:
            raise InferenceError(f"Falha ao executar a inferencia:\n{exc}") from exc

        return self._postprocess(
            outputs[0], image.shape[1], image.shape[0], scale, pad_x, pad_y
        )

    # ------------------------------------------------------------ pre-process
    def _preprocess(
        self, image: np.ndarray
    ) -> tuple[np.ndarray, float, float, float]:
        """Letterbox para input_size x input_size; retorna tensor e parametros."""
        size = self._input_size
        h, w = image.shape[:2]
        scale = min(size / w, size / h)
        new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))

        resized = self._resize(image, new_w, new_h)

        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        pad_x = (size - new_w) / 2.0
        pad_y = (size - new_h) / 2.0
        top, left = int(pad_y), int(pad_x)
        canvas[top : top + new_h, left : left + new_w] = resized

        # HWC RGB uint8 -> NCHW float32 normalizado 0..1.
        tensor = canvas.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))[np.newaxis, ...]
        return np.ascontiguousarray(tensor), scale, pad_x, pad_y

    @staticmethod
    def _resize(image: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
        """Redimensiona com interpolacao bilinear (cv2 ou Pillow)."""
        if HAS_CV2:
            return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        # Fallback de boa qualidade sem OpenCV: Pillow (sempre disponivel).
        from PIL import Image

        pil = Image.fromarray(image).resize((new_w, new_h), Image.BILINEAR)
        return np.asarray(pil, dtype=np.uint8)

    # ----------------------------------------------------------- pos-process
    def _postprocess(
        self,
        output: np.ndarray,
        img_w: int,
        img_h: int,
        scale: float,
        pad_x: float,
        pad_y: float,
    ) -> list[Detection]:
        """Converte a saida YOLOv8 em deteccoes em pixel da imagem original."""
        preds = np.asarray(output)
        # Saida YOLOv8: (1, 4+nc, n). Normaliza para (n, 4+nc).
        if preds.ndim == 3:
            preds = preds[0]
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T
        if preds.shape[1] < 5:
            return []

        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(class_scores.shape[0]), class_ids]

        keep = confidences >= self.conf_threshold
        boxes_xywh = boxes_xywh[keep]
        class_ids = class_ids[keep]
        confidences = confidences[keep]
        if boxes_xywh.shape[0] == 0:
            return []

        # cx,cy,w,h (espaco letterbox) -> x1,y1,x2,y2 na imagem original.
        cx, cy = boxes_xywh[:, 0], boxes_xywh[:, 1]
        bw, bh = boxes_xywh[:, 2], boxes_xywh[:, 3]
        x1 = (cx - bw / 2.0 - pad_x) / scale
        y1 = (cy - bh / 2.0 - pad_y) / scale
        x2 = (cx + bw / 2.0 - pad_x) / scale
        y2 = (cy + bh / 2.0 - pad_y) / scale
        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

        keep_idx = self._nms_per_class(
            boxes_xyxy, confidences, class_ids, self.iou_threshold
        )

        detections: list[Detection] = []
        for i in keep_idx:
            det = Detection(
                class_id=int(class_ids[i]),
                x1=float(boxes_xyxy[i, 0]),
                y1=float(boxes_xyxy[i, 1]),
                x2=float(boxes_xyxy[i, 2]),
                y2=float(boxes_xyxy[i, 3]),
                confidence=float(confidences[i]),
            )
            det.normalized()
            detections.append(det.clamp(img_w, img_h))
        return detections

    @classmethod
    def _nms_per_class(
        cls,
        boxes: np.ndarray,
        scores: np.ndarray,
        class_ids: np.ndarray,
        iou_threshold: float,
    ) -> list[int]:
        """NMS por classe (como o YOLOv8 padrao: nao suprime entre classes).

        Usa o truque de deslocar as caixas por classe para que o NMS global
        nunca compare caixas de classes diferentes.
        """
        if boxes.shape[0] == 0:
            return []
        max_coord = float(boxes.max()) if boxes.size else 0.0
        offset = (class_ids.astype(np.float64) * (max_coord + 1.0))[:, None]
        shifted = boxes.astype(np.float64) + offset
        return cls._nms(shifted, scores, iou_threshold)

    @staticmethod
    def _nms(
        boxes: np.ndarray, scores: np.ndarray, iou_threshold: float
    ) -> list[int]:
        """Non-Maximum Suppression (greedy) sobre caixas xyxy."""
        if boxes.shape[0] == 0:
            return []
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
        order = scores.argsort()[::-1]

        keep: list[int] = []
        while order.size > 0:
            i = int(order[0])
            keep.append(i)
            if order.size == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(x1[i], x1[rest])
            yy1 = np.maximum(y1[i], y1[rest])
            xx2 = np.minimum(x2[i], x2[rest])
            yy2 = np.minimum(y2[i], y2[rest])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            union = areas[i] + areas[rest] - inter
            iou = np.where(union > 0, inter / union, 0.0)
            order = rest[iou <= iou_threshold]
        return keep
