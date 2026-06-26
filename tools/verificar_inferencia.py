"""Verificacao do pipeline de inferencia YOLOv8 (ONNX) de ponta a ponta.

Constroi um modelo ONNX com a MESMA assinatura de saida do YOLOv8
(saida (1, 4+nc, 8400)) e caixas plantadas em posicoes conhecidas, executa
pelo onnxruntime atraves de YoloOnnxInference e confere que:
  - o letterbox e a inversao de coordenadas estao corretos;
  - a classe (argmax) e a confianca sao lidas corretamente;
  - os nomes de classe vem do metadata;
  - os caminhos de erro levantam InferenceError.

Nao depende de rede nem de pesos reais: valida exclusivamente o codigo do app.

Uso: python tools/verificar_inferencia.py
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import onnx
from onnx import TensorProto, helper

from yolo_annotator.core.inference import InferenceError, YoloOnnxInference

SIZE = 640
NC = 80
N = 8400

# Nomes de classe (estilo COCO reduzido para o teste).
NAMES = {i: f"classe_{i}" for i in range(NC)}
NAMES.update({0: "pessoa", 2: "carro", 5: "onibus"})


def build_test_model(path: str) -> None:
    """Cria um ONNX que devolve uma saida constante (1, 4+NC, N) do YOLOv8."""
    data = np.zeros((4 + NC, N), dtype=np.float32)
    # Caixa A no ancora 0: centro (320,160), w=100, h=200, classe 2 (carro), score 0.90
    data[0, 0], data[1, 0], data[2, 0], data[3, 0] = 320.0, 160.0, 100.0, 200.0
    data[4 + 2, 0] = 0.90
    # Caixa B no ancora 1: centro (500,400), w=80, h=80, classe 5 (onibus), score 0.80
    data[0, 1], data[1, 1], data[2, 1], data[3, 1] = 500.0, 400.0, 80.0, 80.0
    data[4 + 5, 1] = 0.80
    out = data[np.newaxis, ...]  # (1, 84, 8400)

    const = helper.make_node(
        "Constant",
        inputs=[],
        outputs=["output"],
        value=helper.make_tensor(
            "val", TensorProto.FLOAT, list(out.shape), out.flatten().tolist()
        ),
    )
    x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, SIZE, SIZE])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4 + NC, N])
    graph = helper.make_graph([const], "yolov8_signature_test", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    # Metadata de nomes no formato do YOLOv8.
    entry = model.metadata_props.add()
    entry.key = "names"
    entry.value = str(NAMES)
    onnx.save(model, path)


def approx(a: float, b: float, tol: float = 1.5) -> bool:
    return abs(a - b) <= tol


def main() -> int:
    scratch = os.environ.get("TEMP", ROOT)
    model_path = os.path.join(scratch, "yolov8_signature_test.onnx")
    build_test_model(model_path)
    print(f"Modelo de teste criado: {model_path}")

    inf = YoloOnnxInference(conf_threshold=0.25, iou_threshold=0.45)

    # 1) infer sem modelo carregado deve levantar InferenceError.
    try:
        inf.infer(np.zeros((10, 10, 3), dtype=np.uint8))
        print("FALHA: infer sem modelo nao levantou erro")
        return 1
    except InferenceError:
        print("OK  : infer sem modelo carregado levanta InferenceError")

    # 2) carregar arquivo inexistente deve levantar InferenceError.
    try:
        inf.load(os.path.join(scratch, "nao_existe.onnx"))
        print("FALHA: load de arquivo inexistente nao levantou erro")
        return 1
    except InferenceError:
        print("OK  : load de modelo invalido levanta InferenceError")

    # 3) carrega o modelo de teste.
    inf.load(model_path)
    assert inf.is_loaded(), "modelo deveria estar carregado"
    assert inf.input_size() == SIZE, f"input_size {inf.input_size()} != {SIZE}"
    names = inf.class_names()
    assert names[2] == "carro" and names[5] == "onibus", "nomes de classe incorretos"
    print(f"OK  : modelo carregado, {len(names)} classes, input {inf.input_size()}")

    # 4) inferencia sobre imagem 1280x720 (RGB).
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    dets = inf.infer(img)
    dets = sorted(dets, key=lambda d: d.x1)  # ordena por x para comparar
    assert len(dets) == 2, f"esperava 2 deteccoes, obtive {len(dets)}"

    # Esperado (scale=0.5, pad_x=0, pad_y=140):
    #  A -> (540, 0, 740, 240), classe 2 (carro), conf 0.90
    #  B -> (920, 440, 1080, 600), classe 5 (onibus), conf 0.80
    a, b = dets[0], dets[1]
    print(f"     A: cls={a.class_id} conf={a.confidence:.2f} "
          f"box=({a.x1:.0f},{a.y1:.0f},{a.x2:.0f},{a.y2:.0f})")
    print(f"     B: cls={b.class_id} conf={b.confidence:.2f} "
          f"box=({b.x1:.0f},{b.y1:.0f},{b.x2:.0f},{b.y2:.0f})")

    ok = (
        a.class_id == 2 and approx(a.confidence, 0.90, 0.01)
        and approx(a.x1, 540) and approx(a.y1, 0) and approx(a.x2, 740) and approx(a.y2, 240)
        and b.class_id == 5 and approx(b.confidence, 0.80, 0.01)
        and approx(b.x1, 920) and approx(b.y1, 440) and approx(b.x2, 1080) and approx(b.y2, 600)
    )
    if not ok:
        print("FALHA: coordenadas/classe/confianca fora do esperado")
        return 1
    print("OK  : letterbox, inversao de coordenadas, classe e confianca corretos")

    # 5) limiar de confianca filtra a caixa B (0.80 < 0.85).
    inf.conf_threshold = 0.85
    dets2 = inf.infer(img)
    assert len(dets2) == 1 and dets2[0].class_id == 2, "filtro de confianca falhou"
    print("OK  : limiar de confianca filtra deteccoes corretamente")

    print("\nTODOS OS TESTES PASSARAM.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
