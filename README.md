# YOLO Annotator

Ferramenta de anotacao de imagens e videos para treino de modelos
**YOLOv8**, com interface grafica em **PySide6 (Qt6)**. Permite carregar
um modelo ONNX, executar inferencia, ajustar manualmente as caixas
delimitadoras (bounding boxes), gerenciar classes e exportar o resultado
no formato de dataset YOLOv8.

A **anotacao de imagens** esta totalmente funcional: carregue um modelo
YOLOv8 em ONNX, execute a inferencia, ajuste as caixas manualmente e
exporte no formato de dataset YOLOv8. A **anotacao de video** (navegacao
quadro-a-quadro) sera concluida em uma proxima etapa.

---

## Pacotes utilizados

### Obrigatorios

| Pacote          | Para que serve                                                            |
|-----------------|---------------------------------------------------------------------------|
| **PySide6**     | Toolkit grafico (Qt6): janelas, telas, dialogos, canvas de anotacao.      |
| **numpy**       | Representacao das imagens como `ndarray` RGB uint8 e calculos numericos.  |
| **Pillow**      | Leitura/escrita de imagens e redimensionamento bilinear (letterbox).      |
| **onnxruntime** | Executar o modelo YOLOv8 exportado em `.onnx` (inferencia real).          |

### Opcionais

| Pacote            | Para que serve                                                              |
|-------------------|-----------------------------------------------------------------------------|
| **opencv-python** | Leitura de video quadro-a-quadro (etapa de video, a ser concluida).         |

---

## Arquitetura e arvore de classes

A camada **core** e independente de Qt (apenas stdlib + numpy, com
imports opcionais protegidos). A camada de **interface** (widgets,
dialogs, screens) depende do PySide6.

```
yolo_annotator/
├── app.py                     # create_app() / run(): cria QApplication e MainWindow
├── main_window.py             # MainWindow: orquestra telas, sinais e logica
│
├── core/                      # NUCLEO sem Qt (stdlib + numpy)
│   ├── detection.py           # Detection: caixa em pixels, conversao YOLO normalizado
│   ├── label_classes.py       # ClassRegistry: gerencia nomes/ids das classes
│   ├── inference.py           # YoloOnnxInference: executa o modelo YOLOv8 em ONNX
│   ├── video_source.py        # VideoSource: navegacao quadro-a-quadro (etapa de video)
│   ├── dataset_exporter.py    # YoloDatasetExporter: escreve images/ labels/ data.yaml
│   └── project_state.py       # AnnotationSession / FrameSample: estado da sessao
│
├── widgets/                   # COMPONENTES de UI reutilizaveis
│   ├── colors.py              # class_color(): paleta deterministica por classe
│   ├── qimage_utils.py        # conversao ndarray <-> QImage/QPixmap
│   ├── bounding_box_item.py   # EditableBoxItem: caixa arrastavel/redimensionavel
│   ├── annotation_canvas.py   # AnnotationCanvas: visualizacao e edicao das caixas
│   ├── class_panel.py         # ClassPanel: lista e edicao de classes
│   └── detection_panel.py     # DetectionPanel: tabela de deteccoes da imagem
│
├── dialogs/                   # JANELAS de dialogo
│   ├── model_dialog.py        # ModelDialog: escolher .onnx + limiares conf/iou
│   ├── export_dialog.py       # ExportDialog: configurar exportacao do dataset
│   ├── settings_dialog.py     # SettingsDialog: preferencias do app
│   └── about_dialog.py        # AboutDialog: sobre o aplicativo
│
├── screens/                   # TELAS principais (paginas do QStackedWidget)
│   ├── welcome_screen.py      # WelcomeScreen: tela inicial
│   ├── image_screen.py        # ImageScreen: anotacao de imagem
│   └── video_screen.py        # VideoScreen: anotacao de video quadro-a-quadro
│
└── resources/
    └── style.qss              # folha de estilo (tema) da aplicacao
```

---

## Instalacao

Requer **Python 3.12**.

```bash
# (opcional) criar e ativar um ambiente virtual
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

# instalar dependencias
pip install -r requirements.txt
```

Para habilitar a inferencia e a leitura de video **reais**, instale
tambem os pacotes opcionais:

```bash
pip install onnxruntime opencv-python
```

---

## Como rodar

```bash
python main.py
```

### Inferencia de imagem (passo a passo)

1. **Carregar Modelo ONNX** e selecionar um `.onnx` exportado do YOLOv8.
2. **Anotar Imagem** e abrir a imagem desejada.
3. **Inferir**: o modelo gera as caixas com classe e confianca.
4. Ajustar as caixas (arrastar/redimensionar), trocar classes ou criar
   novas caixas manualmente.
5. **Salvar Rotulo (YOLO)**: exporta a imagem e o rotulo no formato YOLOv8.

> Sem um modelo carregado, o botao *Inferir* avisa que e necessario
> carregar um `.onnx` primeiro. Erros de modelo (arquivo invalido, etc.)
> sao exibidos em uma mensagem clara.

### Verificacao

Os scripts em `tools/` validam o pipeline sem depender de pesos reais:

```bash
python tools/verificar_inferencia.py     # pre/pos-processamento + NMS + letterbox
python tools/verificar_fluxo_imagem.py    # fluxo completo: modelo -> imagem -> export
```

---

## Como exportar um modelo YOLOv8 para ONNX

A partir de um modelo treinado com a biblioteca `ultralytics`:

```bash
pip install ultralytics
yolo export model=yolov8n.pt format=onnx        # gera yolov8n.onnx
```

O `.onnx` resultante ja inclui os nomes das classes no metadata, que o
aplicativo le automaticamente.

---

## Telas do aplicativo

### 1. Tela Inicial (`WelcomeScreen`)

Tela de boas-vindas centralizada com o titulo **YOLO Annotator**, um
subtitulo explicativo, um indicador do **status do modelo** (nenhum
modelo carregado ou nome do arquivo) e tres botoes grandes:
**Carregar Modelo ONNX**, **Anotar Imagem** e **Anotar Video**. O status
indica o modelo carregado e o numero de classes detectadas.

### 2. Tela de Anotacao de Imagem (`ImageScreen`)

Fluxo completo de anotacao de uma imagem:

- **Barra de ferramentas** superior: *Abrir Imagem*, *Inferir*,
  *Adicionar Caixa*, *Modo Desenho*, *Remover Caixa*,
  *Salvar Rotulo (YOLO)* e *Voltar*.
- **Centro**: o `AnnotationCanvas`, onde as caixas podem ser movidas,
  redimensionadas pelas 8 alcas, criadas por arrasto (modo desenho) e
  selecionadas.
- **Direita**: `ClassPanel` (gerencia as classes, com cor por classe)
  acima e `DetectionPanel` (lista das deteccoes com classe e confianca)
  abaixo.

O usuario pode rodar a inferencia, corrigir as caixas manualmente,
trocar classes e salvar o rotulo no formato YOLO.

### 3. Tela de Anotacao de Video (`VideoScreen`)

Anotacao **quadro-a-quadro** para montar um dataset:

- **Barra de ferramentas** com as mesmas acoes de edicao da tela de
  imagem (*Abrir Video*, *Inferir*, *Adicionar Caixa*, *Modo Desenho*,
  *Remover Caixa*, *Voltar*).
- **Centro**: o mesmo `AnnotationCanvas`.
- **Barra de navegacao** inferior: *<< Anterior*, indicador
  *Frame X / N*, *Proximo >>*, *Validar Frame (adicionar ao dataset)*,
  contador *Imagens no dataset: K* e *Salvar Dataset*.
- **Direita**: `ClassPanel` + `DetectionPanel`.

Cada quadro pode ser inferido, corrigido e **validado** (adicionado ao
buffer do dataset). Ao final, o conjunto e exportado no formato YOLOv8.

---

## Formato do dataset exportado

A exportacao (via `YoloDatasetExporter`) produz a estrutura padrao do
YOLOv8:

```
<saida>/
├── images/          # imagens .jpg
├── labels/          # rotulos .txt (uma linha por caixa)
└── data.yaml        # train/val, nc e names das classes
```

Cada linha de rotulo segue o formato YOLO normalizado:

```
<class_id> <xc> <yc> <w> <h>
```

com coordenadas relativas (0..1) e seis casas decimais.

---

## Autor

Projeto academico de Interacao Humano-Computador (IHC).
