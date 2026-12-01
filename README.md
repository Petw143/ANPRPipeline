# Pipeline de Detecção e Leitura de Placas Veiculares

Este projeto implementa um pipeline em Python para detectar veículos e placas em imagens, validar a relação geométrica entre ambos, reconhecer os caracteres e validar o formato da placa brasileira.

## Funcionalidades

- Detecção de veículo e placa com YOLO.
- Validação espacial para verificar se a placa está dentro do veículo.
- Recorte da placa e correção de perspectiva ou melhoria visual somente quando necessária.
- Classificação da placa como Mercosul ou antiga.
- Reconhecimento dos caracteres com modelos específicos para cada padrão.
- Ordenação dos caracteres pela posição horizontal.
- Validação final com regex e correção controlada de confusões comuns de OCR.
- Execução em lote, processamento de uma imagem e modo de debug.
- Benchmark isolado dos modelos e do pipeline completo.

## Requisitos

- Python 3.10 ou superior.
- Dependências do projeto listadas em `requirements.txt`.
- Modelos armazenados em `Models/`.
- Imagens de teste em `Dataset/Test/` e rótulos em `Dataset/dataset_rotulos.json`.

Instalação em ambiente Windows:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Execução do pipeline

Use o ponto de entrada principal:

```powershell
python main.py
```

O programa oferece:

1. Processar todas as imagens de `Dataset/Test/`.
2. Processar apenas as primeiras 10 imagens.
3. Processar uma imagem informada pelo usuário.
4. Executar o modo de debug e salvar pré-processamentos em `crops_debug/`.

Também é possível escolher a classificação da placa por modelo YOLO ou pela análise de cor HSV. O modo YOLO é o padrão.

O processamento em lote não cria arquivos estáticos automaticamente. Quando necessário para depuração, a exportação pode ser habilitada explicitamente pelo parâmetro `gerar_arquivo_resultados=True` na função `processar_diretorio_teste()`.

## Fluxo de processamento

1. Um modelo YOLO detecta o veículo e a placa na imagem original.
2. `is_placa_dentro_do_carro.py` verifica a compatibilidade geométrica entre as duas detecções.
3. `crop_placa.py` recorta a região da placa.
4. A perspectiva e a qualidade da imagem são avaliadas; correções são aplicadas apenas quando indicadas.
5. O tipo da placa é identificado pelo modelo YOLO ou pela heurística HSV.
6. São carregados os modelos adequados para os caracteres Mercosul ou RENAVAM.
7. As detecções são ordenadas pela posição horizontal.
8. A string final passa pela validação e pelas correções de regex.

Quando a relação entre placa e veículo não é válida, o pipeline interrompe o processamento da imagem com `PlacaForaDoCarroException`.

## Estrutura do projeto

```text
Pipeline-Deteccao/
├── main.py                 # Interface e avaliação em lote
├── pipeline.py             # Orquestração das etapas
├── requirements.txt
├── README.md
├── Dataset/
│   ├── dataset_rotulos.json
│   └── Test/               # Imagens de avaliação
├── Functions/              # Processamento, validação e utilitários
├── Models/                 # Pesos YOLO organizados por versão e tamanho
├── scripts/
│   └── exportar_modelos.py # Exportação reproduzível para ONNX, NCNN e TensorRT
├── Benchmark/
│   ├── core.py             # API pública neutra de medição
│   ├── benchmark.py        # CLI neutro para modelos configuráveis
│   ├── benchmark_placas.py # Adaptador específico deste pipeline
│   ├── benchmark.md
│   └── benchmark_results/
├── ACDSA/
└── Notebooks/
```

Os diretórios `Dataset/`, `runs/`, `crops_placas/` e `crops_debug/` podem ser ignorados pelo controle de versão conforme necessário.

## Módulos principais

- `pipeline.py`: coordena detecção, validação, crop, classificação e OCR.
- `main.py`: interface interativa e avaliação das imagens de teste.
- `Functions/cache_modelos.py`: reutiliza modelos carregados em memória.
- `Functions/is_placa_dentro_do_carro.py`: valida a relação entre placa e veículo.
- `Functions/crop_placa.py`: recorta a placa detectada.
- `Functions/corrigir_perspectiva.py`: aplica correção condicional de perspectiva.
- `Functions/melhorar_qualidade_placa.py`: melhora contraste e nitidez do crop.
- `Functions/classificar_placa_por_cor.py`: classificação alternativa por HSV.
- `Functions/ordenar_deteccoes_por_x.py`: ordena os caracteres visualmente.
- `Functions/validar_placa_mercosul.py`: valida formatos e corrige confusões comuns.
- `Functions/validar_placa_tolerancia.py`: análise auxiliar; não substitui a validação final.

## Classificação Mercosul/antiga

A classificação suporta duas estratégias:

- **YOLO**: usa um modelo dedicado de classificação.
- **HSV**: identifica características visuais da faixa azul das placas Mercosul.

A opção por HSV pode utilizar fallback para o modelo YOLO quando a confiança visual não é suficiente.

## Benchmark

O benchmark está dividido em duas camadas:

- `Benchmark/core.py`: API pública neutra para medição, warm-up, resumo e exportação.
- `Benchmark/benchmark.py`: CLI neutro para executar modelos fornecidos por caminho.
- `Benchmark/benchmark_placas.py`: adaptador específico das famílias e do pipeline de placas.

Para executar o benchmark neutro:

```powershell
python Benchmark/benchmark.py --model modelo-a=caminho/modelo.pt --images Dataset/Test/1.jpg Dataset/Test/2.jpg --warmup 3 --repetitions 10 --output Benchmark/benchmark_results
```

Para executar o benchmark específico das placas pelo adaptador integrado:

```powershell
python Benchmark/benchmark.py --adapter Benchmark/benchmark_placas.py --images Dataset/Test/1.jpg Dataset/Test/2.jpg --warmup 3 --repetitions 10 --pipeline --output Benchmark/benchmark_results
```

O adaptador específico também pode ser executado diretamente:

```powershell
python Benchmark/benchmark_placas.py --warmup 3 --pipeline --output Benchmark/benchmark_results
```

As opções principais do adaptador específico são:

- `--images`: lista de imagens usadas no benchmark.
- `--warmup`: quantidade de execuções de aquecimento.
- `--pipeline`: ativa a medição end-to-end.
- `--output`: diretório de saída dos resultados.

Os resultados são escritos em `Benchmark/benchmark_results/`:

- `raw_measurements.csv`: medições individuais.
- `summary.csv`: média, desvio padrão, mínimo e máximo.
- `summary.json`: protocolo e resultados consolidados.
- `hsv_vs_yolo.csv`: comparação individual do classificador.
- `pipeline_hsv_vs_yolo.csv`: comparação do pipeline completo.
- `hsv_fallback_summary.csv`: distribuição do fallback HSV/YOLO.

Um adaptador mínimo para reutilização em outro projeto está em `Benchmark/adapter_exemplo.py`. Ele demonstra a interface necessária sem acoplar o core aos nomes do pipeline de placas.

Os testes da camada neutra podem ser executados com:

```powershell
python -m unittest Benchmark/tests/test_core.py -v
```

## Avaliação funcional

A avaliação usa os rótulos em `Dataset/dataset_rotulos.json` para comparar:

- placa prevista com placa esperada;
- padrão previsto com padrão esperado;
- acertos e erros de OCR;
- placas válidas e inválidas pelo regex;
- casos com placa fora do carro;
- erros gerais de detecção.

A exportação em `resultados_pipeline_modelo.json` é opcional e não ocorre automaticamente durante a execução normal.

## Exportação de modelos (ONNX, NCNN e TensorRT)

Use [scripts/exportar_modelos.py](scripts/exportar_modelos.py) para exportar as 4 famílias do pipeline (`detection`, `classification`, `mercosur`, `renavam`) a partir de `Models/V26/`:

```bash
# Simular argumentos e validar compatibilidade end2end sem gerar artefatos
python scripts/exportar_modelos.py --formatos onnx ncnn engine --dry-run

# Exportar preset padrão M-N-M-M para ONNX (shape estático + simplify=True)
python scripts/exportar_modelos.py --formatos onnx

# Exportar para Raspberry Pi 5 (NCNN ARM NEON)
python scripts/exportar_modelos.py --formatos ncnn

# Exportar para NVIDIA Jetson Orin Nano (TensorRT FP16 — executar na própria Jetson)
python scripts/exportar_modelos.py --formatos engine --device 0

# Exportar com quantização INT8 PTQ (usando os conjuntos gerados em Dataset/Quantizacao/calibracao)
python scripts/exportar_modelos.py --formatos onnx --int8 --calibracao-dir Dataset/Quantizacao/calibracao --padronizar-nomes

# Precisão mista por família (ex.: detecção em INT8 + classificação/OCR em FP16 no TensorRT da Jetson)
python scripts/exportar_modelos.py --formatos engine --calibracao-dir Dataset/Quantizacao/calibracao --precisao-por-familia detection=int8 classification=fp16 mercosur=fp16 renavam=fp16 --device 0
```

> **Compatibilidade do OCR YOLO26 e TensorRT:** os modelos `mercosur` e `renavam` são exportados por padrão com `end2end=False` e `nms=False`, preservando a semântica `end2end=False, iou=0.25` usada em `detectar_e_ler_caracteres()` no [pipeline.py](pipeline.py). A exportação `.engine` (FP16/INT8) exige GPU NVIDIA/CUDA local e deve ser executada diretamente na Jetson Orin Nano. Cada execução também gera um JSON com formato, tamanho em MiB, `imgsz`, precisão, inspeção ONNX e diagnóstico `end2end`.

## Artefatos locais

Dependendo da operação realizada, podem ser criados:

- `crops_placas/`: recortes da placa.
- `crops_debug/`: imagens intermediárias do pré-processamento.
- `runs/`: saídas do YOLO.
- `Benchmark/benchmark_results/`: resultados do benchmark.

Esses arquivos são considerados resultados locais e não são necessários para o funcionamento do pipeline a partir do código-fonte.

## Limitações

- A qualidade do OCR depende do crop, da iluminação e da calibração dos modelos.
- A classificação precisa distinguir layouts visualmente semelhantes.
- O uso de regex valida estrutura, mas não garante que a placa exista ou pertença ao veículo.
- Diferentes versões dos modelos podem produzir resultados incompatíveis sem reavaliação completa.
- O desempenho varia conforme CPU, GPU, drivers CUDA e resolução das imagens.
