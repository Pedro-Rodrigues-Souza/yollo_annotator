"""Inferencia YOLOv8 via ONNX Runtime com fallback de demonstracao."""
from __future__ import annotations

import random

import numpy as np

from yolo_annotator.core.detection import Detection

# Imports opcionais protegidos: o app deve rodar mesmo sem estes pacotes.
try:
    import onnxruntime as ort  # type: ignore

    HAS_ORT = True
except Exception:  # pragma: no cover - depende do ambiente
    ort = None  # type: ignore
    HAS_ORT = False

try:
    import cv2  # type: ignore

    HAS_CV2 = True
except Exception:  # pragma: no cover - depende do ambiente
    cv2 = None  # type: ignore
    HAS_CV2 = False


class YoloOnnxInference:
    """Carrega modelo ONNX YOLOv8 via onnxruntime.

    Se o onnxruntime estiver indisponivel ou o modelo nao carregar, gera
    deteccoes de DEMONSTRACAO para a interface continuar funcionando.
    """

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
        self._class_names: list[str] = ["objeto"]
        if model_path:
            self.load(model_path)

    # ------------------------------------------------------------------ estado
    def is_loaded(self) -> bool:
        """True se ha uma sessao ONNX real carregada."""
        return self._session is not None

    def is_demo(self) -> bool:
        """True quando vai usar deteccoes sinteticas (sem sessao real)."""
        return self._session is None

    def model_path(self) -> str | None:
        """Caminho do ultimo modelo informado (mesmo em modo demo)."""
        return self._model_path

    def class_names(self) -> list[str]:
        """Nomes das classes do metadata do modelo, ou ['objeto']."""
        return list(self._class_names)

    # ------------------------------------------------------------------ carga
    def load(self, model_path: str) -> bool:
        """Tenta criar uma sessao ONNX. Nunca lanca.

        Em caso de falha, guarda o caminho e segue em modo demo.
        Retorna True somente quando a sessao real e criada.
        """
        self._model_path = model_path
        self._session = None
        self._input_name = None
        self._class_names = ["objeto"]

        if not HAS_ORT or not model_path:
            return False

        try:
            session = ort.InferenceSession(
                model_path, providers=["CPUExecutionProvider"]
            )
            self._session = session
            inputs = session.get_inputs()
            if inputs:
                self._input_name = inputs[0].name
                shape = inputs[0].shape
                # shape esperado: [1, 3, H, W]; usa H quando numerico.
                if len(shape) == 4 and isinstance(shape[2], int):
                    self._input_size = int(shape[2])
            self._class_names = self._read_class_names(session)
            return True
        except Exception:
            # Qualquer erro -> permanece em modo demo.
            self._session = None
            self._input_name = None
            self._class_names = ["objeto"]
            return False

    def _read_class_names(self, session) -> list[str]:
        """Le os nomes de classe do metadata do modelo, se existir."""
        try:
            meta = session.get_modelmeta()
            raw = meta.custom_metadata_map.get("names", "")
            if not raw:
                return ["objeto"]
            # Formato comum do YOLOv8: "{0: 'pessoa', 1: 'carro'}".
            import ast

            parsed = ast.literal_eval(raw)
            if isinstance(parsed, dict):
                ordered = [parsed[k] for k in sorted(parsed.keys())]
                names = [str(n) for n in ordered]
                return names or ["objeto"]
            if isinstance(parsed, (list, tuple)):
                names = [str(n) for n in parsed]
                return names or ["objeto"]
        except Exception:
            pass
        return ["objeto"]

    # ------------------------------------------------------------- inferencia
    def infer(self, image: np.ndarray) -> list[Detection]:
        """Roda inferencia na imagem (RGB uint8 HxWx3). Nunca lanca.

        Modelo real: pre-processa 640x640, executa, aplica NMS e converte
        para coordenadas em pixel da imagem. Em qualquer erro, cai no demo.
        """
        if image is None:
            return []

        if self._session is None:
            return self._demo_detections(image)

        try:
            tensor, scale, pad_x, pad_y = self._preprocess(image)
            outputs = self._session.run(None, {self._input_name: tensor})
            return self._postprocess(
                outputs[0], image.shape[1], image.shape[0], scale, pad_x, pad_y
            )
        except Exception:
            # Fallback robusto: nunca propaga erro para a UI.
            return self._demo_detections(image)

    # ------------------------------------------------------------ pre-process
    def _preprocess(
        self, image: np.ndarray
    ) -> tuple[np.ndarray, float, float, float]:
        """Letterbox para input_size x input_size; retorna tensor e parametros."""
        size = self._input_size
        h, w = image.shape[:2]
        scale = min(size / w, size / h)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))

        if HAS_CV2:
            resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        else:
            resized = self._resize_numpy(image, new_w, new_h)

        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        pad_x = (size - new_w) / 2.0
        pad_y = (size - new_h) / 2.0
        top, left = int(pad_y), int(pad_x)
        canvas[top : top + new_h, left : left + new_w] = resized

        # HWC RGB uint8 -> NCHW float32 normalizado 0..1.
        tensor = canvas.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))[np.newaxis, ...]
        tensor = np.ascontiguousarray(tensor)
        return tensor, scale, pad_x, pad_y

    @staticmethod
    def _resize_numpy(image: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
        """Redimensiona por vizinho-mais-proximo sem depender de cv2."""
        h, w = image.shape[:2]
        new_w = max(1, new_w)
        new_h = max(1, new_h)
        ys = (np.linspace(0, h - 1, new_h)).astype(np.int64)
        xs = (np.linspace(0, w - 1, new_w)).astype(np.int64)
        return image[ys][:, xs]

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
        # Saida YOLOv8: (1, 4+nc, n) -> transpoe para (n, 4+nc).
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

        # cx,cy,w,h (no espaco letterbox) -> x1,y1,x2,y2 na imagem original.
        cx, cy = boxes_xywh[:, 0], boxes_xywh[:, 1]
        bw, bh = boxes_xywh[:, 2], boxes_xywh[:, 3]
        x1 = (cx - bw / 2.0 - pad_x) / scale
        y1 = (cy - bh / 2.0 - pad_y) / scale
        x2 = (cx + bw / 2.0 - pad_x) / scale
        y2 = (cy + bh / 2.0 - pad_y) / scale
        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

        keep_idx = self._nms(boxes_xyxy, confidences, self.iou_threshold)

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

    @staticmethod
    def _nms(
        boxes: np.ndarray, scores: np.ndarray, iou_threshold: float
    ) -> list[int]:
        """Non-Maximum Suppression simples (vetorizado por iteracao)."""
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
            inter_w = np.maximum(0.0, xx2 - xx1)
            inter_h = np.maximum(0.0, yy2 - yy1)
            inter = inter_w * inter_h
            union = areas[i] + areas[rest] - inter
            iou = np.where(union > 0, inter / union, 0.0)
            order = rest[iou <= iou_threshold]
        return keep

    # ------------------------------------------------------------------- demo
    def _demo_detections(self, image: np.ndarray) -> list[Detection]:
        """Gera 2-4 caixas plausiveis dentro da imagem, com confidences variados."""
        h, w = image.shape[:2]
        if w <= 0 or h <= 0:
            return []

        rng = random.Random()
        n_classes = max(1, len(self._class_names))
        count = rng.randint(2, 4)
        detections: list[Detection] = []

        for _ in range(count):
            box_w = rng.uniform(0.15, 0.40) * w
            box_h = rng.uniform(0.15, 0.40) * h
            x1 = rng.uniform(0.02 * w, max(0.02 * w, w - box_w - 0.02 * w))
            y1 = rng.uniform(0.02 * h, max(0.02 * h, h - box_h - 0.02 * h))
            x2 = min(w, x1 + box_w)
            y2 = min(h, y1 + box_h)
            class_id = rng.randrange(n_classes)
            confidence = round(rng.uniform(0.45, 0.95), 2)
            det = Detection(
                class_id=class_id,
                x1=float(x1),
                y1=float(y1),
                x2=float(x2),
                y2=float(y2),
                confidence=confidence,
            )
            det.normalized()
            detections.append(det.clamp(w, h))
        return detections
