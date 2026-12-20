# ANPRPipeline — Pipeline Modular de Reconhecimento de Placas Veiculares

Pipeline modular em Python para detecção de veículos e placas brasileiras (**Mercosul/PIV `LLLNLNN`** e **RENAVAM/antigo `LLLNNNN`**), validação espacial geométrica, retificação condicional de perspectiva, classificação híbrida de padrão (heurística HSV + *fallback* YOLO26), reconhecimento especializado de caracteres (`end2end=False`, `iou=0.25`) e validação sintática com correção controlada via expressões regulares.

## Funcionalidades

- Detecção conjunta de veículo e placa com YOLO26 (`detection`) e validação espacial geométrica (`is_placa_dentro_do_carro.py`).
- Recorte com *clamping* seguro (`crop_placa.py`), retificação condicional de perspectiva (`corrigir_perspectiva.py`) e ajuste proporcional de qualidade (`melhorar_qualidade_placa.py`).
- Classificação de padrão (**Mercosul** ou **antigo/RENAVAM**) por modelo YOLO dedicado ou heurística HSV com limiar de confiança padrão `0.85` e *fallback* automático para YOLO.
- OCR especializado por padrão (`mercosur` / `renavam`) com carregamento sob demanda (*lazy loading*), cache em memória (`cache_modelos.py`) e ordenação horizontal dos caracteres.
- Validação sintática e correção posicional controlada por regex (`validar_placa_mercosul.py`).
- Modo embarcado sem I/O intermediário em disco (*zero-I/O*) e suporte a múltiplos formatos de inferência (`.pt`, ONNX `.onnx`, NCNN `_ncnn_model` e TensorRT `.engine`).
- Suíte de benchmark neutro (`Benchmark/`) e scripts de experimentos reproduzíveis.

## Requisitos e Instalação

- **Python:** 3.10+
- **Dependências principais:** [requirements.txt](requirements.txt) (`ultralytics`, `opencv-python`, `numpy`, `python-dotenv`, `onnx`, `onnxslim`, `onnxruntime`, `shapely`).
- **Dependências extras (figuras e notebooks):** [requirements-dev.txt](requirements-dev.txt) (`matplotlib`, `Pillow`, `pandas`, `roboflow`).
- **Pesos dos modelos:** armazenados localmente em `Models/` (não versionados no Git).
- **Conjunto de avaliação:** `172` imagens em `Dataset/Test/` e rótulos em `Dataset/dataset_rotulos.json`.

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Para gerar figuras ou executar os notebooks de treinamento, instale também as dependências de desenvolvimento e configure a variável `ROBOFLOW_API_KEY` usando [.env.example](.env.example) como modelo (sem versionar o arquivo `.env`):

```bash
pip install -r requirements-dev.txt
cp .env.example .env
```

## Estrutura do Projeto

```text
ANPRPipeline/
├── main.py                      # CLI interativa e avaliação em lote
├── pipeline.py                  # Orquestração das etapas do pipeline ANPR
├── requirements.txt             # Dependências de execução
├── requirements-dev.txt         # Dependências extras (figuras e notebooks)
├── .env.example                 # Modelo de variáveis de ambiente (Roboflow)
├── Dataset/
│   ├── dataset_rotulos.json     # Rótulos das 172 imagens de avaliação
│   └── Test/                    # Conjunto de teste hold-out
├── Functions/                   # Visão computacional, HSV, cache e regex
├── Models/                      # Pesos locais (.pt/.onnx/...) ignorados no Git
├── scripts/
│   ├── exportar_modelos.py      # Exportação reproduzível ONNX, NCNN e TensorRT
│   └── preparar_calibracao_ptq.py # Preparação de calibração PTQ INT8
├── Benchmark/
│   ├── core.py                  # API neutra (warmup, percentis p50/p95/p99, FPS)
│   ├── benchmark.py             # CLI neutro para modelos configuráveis
│   ├── benchmark_placas.py      # Adaptador específico do pipeline
│   ├── experimentos/            # Scripts dos estudos experimentais
│   ├── resultados_experimentos/ # Tabelas .csv e metadados.json consolidados
│   └── tests/                   # Testes unitários da camada neutra (15 testes)
├── tests/                       # Testes unitários do pipeline e scripts (82 testes)
├── Notebooks/                   # Notebooks de treinamento YOLO26 e YOLO26-OCR
├── TCC02/                       # Código-fonte LaTeX (ECO_artigo_TCC02/) e figuras do artigo
├── ACDSA/                       # Artigo ACDSA e scripts de geração de figuras IEEE
└── docs/                        # Documentos de referência e diretrizes
```

## Resultados Principais (TCC02 — 172 Imagens *Hold-Out*)

Avaliação em bancada CPU x86 (`AMD Ryzen 5 PRO 4650U`, `172` imagens independentes *hold-out*, $\tau_{\mathrm{HSV}} = 0,85$, `ultralytics 8.4.225`):

| Configuração | Detecção (172) | E2E Exato (+Regex) | Mercosul (71) | RENAVAM (100) | CER | Latência Média (p95) | FPS | Disco |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Pipeline* Base (`M-N-M-M`) | 98,84% (170) | 58,72% (101) | 85,92% | 40,00% | 0,2234 | 519,67 ms (646,12 ms) | 1,92 | 129,31 MiB |
| ***Pipeline* Embarcado (`N-N-N-N` + HSV)** | **99,42% (171)** | **63,95% (110)** | 78,87% | 54,00% | 0,1304 | **99,72 ms (139,22 ms)** | **10,03** | **18,61 MiB** |
| **ONNX INT8 Seletivo (`N-N-N-N`, *per-tensor*)** | **99,42% (171)** | **70,35% (121)** | 76,06% | 67,00% | 0,0797 | 173,19 ms (214,55 ms) | 5,77 | **10,90 MiB** |
| **`YOLO26-OCR` *Fine-Tuned* (*Crop*)** | **99,42% (171)** | **90,12% (155)** | **92,96%** | **88,00%** | **0,0299** | 219,69 ms (273,24 ms) | 4,55 | 83,70 MiB |

A classificação híbrida HSV ($\tau_{\mathrm{HSV}} = 0,85$) alcançou **95,91%** de acurácia condicional com redução de **80,21%** na latência da Etapa 2, sem registrar falsas associações veículo–placa nas `172` imagens avaliadas.

## Execução do Pipeline

Ponto de entrada principal (`Linux`, `macOS` ou `Windows`):

```bash
python main.py
```

O menu interativo permite:

1. Processar todas as imagens de `Dataset/Test/`.
2. Processar apenas as primeiras 10 imagens.
3. Processar uma imagem informada pelo usuário.
4. Executar o modo de debug salvando pré-processamentos em `crops_debug/`.

Também é possível selecionar classificação por **YOLO** ou **HSV híbrido** (`limiar_confianca_cor=0.85` por padrão em [pipeline.py](pipeline.py)). A exportação opcional de JSON em lote só ocorre quando habilitada explicitamente (`gerar_arquivo_resultados=True`).

## Exportação e Quantização PTQ

Os pesos `.pt` podem ser exportados para ONNX, NCNN e TensorRT mantendo `end2end=False` e `nms=False` nos reconhecedores de caracteres (`mercosur` e `renavam`):

```bash
# Simular argumentos e validar compatibilidade end2end sem gerar arquivos
python scripts/exportar_modelos.py --formatos onnx ncnn engine --dry-run

# Exportar arranjo compacto N-N-N-N para ONNX (FP32)
python scripts/exportar_modelos.py --preset N-N-N-N --formatos onnx

# Exportar para NCNN (Raspberry Pi 5 / ARM NEON)
python scripts/exportar_modelos.py --preset N-N-N-N --formatos ncnn

# Exportar para TensorRT FP16 (executar na NVIDIA Jetson alvo)
python scripts/exportar_modelos.py --preset N-N-N-N --formatos engine --device 0

# Preparar dados de calibração PTQ e exportar ONNX INT8 seletivo
python scripts/preparar_calibracao_ptq.py --dry-run
python scripts/exportar_modelos.py --preset N-N-N-N --formatos onnx --int8 --calibracao-dir Dataset/Quantizacao/calibracao --padronizar-nomes
```

## Benchmark e Experimentos

A camada de benchmark é dividida entre o núcleo neutro ([Benchmark/core.py](Benchmark/core.py) e [Benchmark/benchmark.py](Benchmark/benchmark.py)) e o adaptador específico do projeto ([Benchmark/benchmark_placas.py](Benchmark/benchmark_placas.py)):

```bash
# Benchmark neutro de modelos individuais
python Benchmark/benchmark.py --model modelo-a=caminho/modelo.pt --images Dataset/Test/1.jpg Dataset/Test/2.jpg --warmup 3 --repetitions 10 --output Benchmark/benchmark_results

# Benchmark integrado do pipeline pelo adaptador
python Benchmark/benchmark.py --adapter Benchmark/benchmark_placas.py --images Dataset/Test/1.jpg Dataset/Test/2.jpg --warmup 3 --repetitions 10 --pipeline --output Benchmark/benchmark_results
```

Os estudos experimentais adicionais ficam em `Benchmark/experimentos/`, com saídas reproduzíveis (`.csv` e `metadados.json`) registradas em [Benchmark/resultados_experimentos/README.md](Benchmark/resultados_experimentos/README.md):

- `avaliar_resolucoes.py` → estudo OFAT de `imgsz` por etapa (`c4_01_resolucoes/`).
- `avaliar_pareto.py` → mapeamento da Fronteira de Pareto entre escalas, modos HSV/YOLO e `imgsz` (`c4_02_pareto/`).
- `avaliar_limiar_hsv.py` → varredura de sensibilidade do limiar $\tau_{\mathrm{HSV}}$ (`t6_04_limiar_hsv/` e `t6_04_limiar_hsv_nnnn/`).
- `avaliar_quantizacao_calibracao.py` → avaliação PTQ ONNX FP32/FP16/INT8 seletivo e *per-channel* (`cx_01_calibracao_int8/` e `cx_01_calibracao_int8_nnnn/`).
- `comparar_yolo26_ocr.py` → comparativo controlado de 6 braços frente ao `YOLO26-OCR` (`c5_03_yolo26_ocr/`).

## Testes Automatizados (97 testes)

Os testes unitários não dependem dos pesos em `Models/` nem de GPU e validam `Functions/`, `pipeline.py`, `main.py`, scripts de exportação/PTQ, scripts experimentais e o núcleo de benchmark:

```bash
# Suíte principal (82 testes)
python -m unittest discover -s tests -v

# Suíte da camada neutra de benchmark e telemetria (15 testes)
python -m unittest discover -s Benchmark/tests -v
```

## Código LaTeX dos Artigos e Apresentação

O código-fonte LaTeX e as figuras do artigo final do TCC02 encontram-se em `TCC02/ECO_artigo_TCC02/` (`access.tex` e `access.pdf`), os slides de defesa em Beamer estão em `TCC02/ECO_beamer/` (`slide.tex` e `slide.pdf`), e o material do artigo aceito na conferência **ACDSA 2027** (junto aos scripts geradores de figuras em português) está em `ACDSA/`.

## Artefatos Locais e Limitações

- Pastas locais como `Models/`, `runs/`, `crops_placas/`, `crops_debug/`, `Benchmark/benchmark_test_results/` e `Dataset/Quantizacao/` são geradas em tempo de execução e ignoradas no Git.
- A qualidade do OCR depende da nitidez do recorte, da iluminação e da resolução de entrada; o uso de regex garante conformidade sintática brasileira (`LLLNLNN` / `LLLNNNN`), mas não substitui verificação semântica externa.
- Pesos exportados para NCNN ou TensorRT exigem validação empírica de latência e acurácia diretamente no hardware embarcado alvo.
