# Arquitetura e metodologia do benchmark

Este documento descreve a metodologia aplicada ao benchmark específico do pipeline de placas.

O código está separado em duas camadas: `core.py` implementa operações neutras de medição, resumo e exportação, sem conhecer classes ou caminhos específicos; `benchmark_placas.py` fornece as configurações, famílias de modelos e integrações próprias deste projeto. O arquivo `benchmark.py` oferece um ponto de entrada neutro que pode medir modelos configuráveis por linha de comando.

# Benchmark de desempenho

## Objetivo

Este benchmark mede o custo de inferência de modelos individuais e de variantes completas de sistemas de visão computacional. A implementação foi separada em uma camada neutra reutilizável e em adaptadores específicos do projeto.

## Arquivos da pasta

- `benchmark.py`: interface de linha de comando pública. Pode medir modelos YOLO diretamente por `--model` ou delegar modelos e sistemas completos a um adaptador por `--adapter`.
- `core.py`: camada neutra de medição, sincronização CUDA, warm-up, repetições, embaralhamento, resumo estatístico (`p50`/`p95`/`p99`/`fps`) e coleta neutra de metadados.
- `telemetria.py`: módulo neutro de medição de tamanho em disco (arquivos e diretórios NCNN), RAM RSS/pico, CUDA VRAM alocada/pico e telemetria não-bloqueante (`tegrastats`, `vcgencmd`, `/sys/class/thermal`).
- `benchmark_placas.py`: adaptador específico multi-formato do pipeline de placas (`.pt`, `.onnx`, `.engine`, `_ncnn_model`), com memória e telemetria.
- `adapter_exemplo.py`: modelo mínimo de adaptador para outro projeto ou pipeline.
- `tests/test_core.py` e `tests/test_telemetria.py`: testes unitários da camada neutra e da telemetria.
- `experimentos/`: scripts isolados específicos do projeto para estudos empíricos (ex.: resolução `imgsz` por etapa e Fronteira de Pareto) com metadados científicos declarados e exportação em CSV + JSON.
- `resultados_experimentos/`: artefatos reprodutíveis em `.csv` e `metadados.json` gerados pelos scripts de `experimentos/` para embasar tabelas e gráficos do TCC/artigo.
- `benchmark_results/`: resultados existentes das execuções específicas deste projeto.

Os diretórios temporários `__pycache__/` e `benchmark_test_results/` não fazem parte da documentação nem do repositório.

## Arquitetura

### Interface neutra

`benchmark.py` não depende dos nomes das famílias de modelos do projeto de placas. Sua operação padrão recebe pares `identificador=caminho` e mede modelos YOLO em imagens fornecidas.

As imagens são preparadas com OpenCV e cada modelo recebe a entrada já convertida em matriz de imagem.

Também é possível fornecer `--adapter` com um arquivo Python que implementa:

- `criar_modelos_individuais(caminhos_imagens)`;
- `criar_variantes_sistema(caminhos_imagens)`, opcional para medição end-to-end.

Cada método deve devolver um dicionário no qual a chave é o identificador da medição e o valor é uma função sem argumentos. A função devolve o resultado da execução e é essa interface que permite substituir o modelo ou pipeline sem alterar o núcleo de benchmark.

### Núcleo de medição

`core.py` oferece:

- sincronização CUDA quando disponível;
- medição em milissegundos com `time.perf_counter()`;
- registro seguro de exceções por execução;
- warm-up configurável;
- medição individual de modelos;
- medição de variantes de sistemas;
- embaralhamento por seed;
- alternância opcional da ordem das variantes;
- resumo com quantidade, média, desvio padrão, mínimo, percentis (`p50`, `p95`, `p99`), máximo e taxa estimada (`fps`);
- coleta neutra de metadados de ambiente (`coletar_metadados_ambiente()` com data, hora, CPU, GPU CUDA e versões de runtime);
- exportação para CSV e JSON.

Nenhuma função do núcleo precisa conhecer o formato interno do pipeline ou os nomes das classes visuais do projeto.

### Adaptador específico de placas

`benchmark_placas.py` contém a integração deste projeto. Ele mede quatro famílias:

- detecção de veículo/placa;
- classificação Mercosul/antiga;
- reconhecimento Mercosul;
- reconhecimento RENAVAM.

As famílias são avaliadas nas versões S, N, M, L e X disponíveis no diretório de modelos. O adaptador prepara entradas distintas: a imagem original para detecção e o crop processado para classificação e OCR.

O adaptador pode medir a inferência individual dos modelos e o pipeline completo, incluindo configuração homogênea por tamanho e uma configuração final definida pelo próprio adaptador. A comparação YOLO/HSV é específica deste projeto e não faz parte do núcleo neutro.

## Protocolo

1. Os modelos ou variantes são construídos antes das medições efetivas.
2. A lista de imagens é validada e usada ciclicamente nas repetições.
3. As execuções de warm-up são realizadas e não entram no resumo.
4. Cada execução é sincronizada com CUDA antes e depois da medição, quando disponível.
5. Os modelos ou variantes são embaralhados por repetição usando uma seed configurável.
6. Execuções com erro são registradas no campo `erro` e excluídas das estatísticas.
7. Média, desvio padrão, mínimo, percentis (`p50_ms`, `p95_ms`, `p99_ms`), máximo e `fps` são calculados por identificador.

O embaralhamento reduz efeitos sistemáticos de ordem, temperatura, frequência da GPU e deriva temporal. O desvio padrão considera apenas as repetições válidas.

## Uso neutro

```powershell
python Benchmark/benchmark.py --model modelo-a=caminho/modelo_a.pt --images imagem1.jpg imagem2.jpg --warmup 3 --repetitions 10 --output benchmark_results
```

Opções principais:

- `--model`: associa um identificador a um arquivo ou diretório de modelo (`.pt`, `.onnx`, `.engine`, `_ncnn_model/`); pode ser repetido.
- `--images`: lista de imagens usadas nas medições.
- `--task`: tarefa do Ultralytics, como `detect`, `classify`, `segment`, `pose` ou `obb`.
- `--device`: dispositivo opcional de inferência no modo `--model` (ex.: `cpu`, `0`, `cuda:0`).
- `--warmup`: quantidade de ciclos de aquecimento.
- `--repetitions`: quantidade de repetições efetivas.
- `--seed`: seed para reproduzir a ordem das execuções.
- `--telemetria` / `--intervalo-telemetria`: coleta térmica/energética não-bloqueante em thread daemon (`off`, `auto`, `tegrastats`, `vcgencmd`, `thermal_sysfs`).
- `--output`: diretório dos resultados.

## Uso com adaptador

O adaptador específico pode ser executado diretamente (inclusive contra diretórios de modelos quantizados/exportados):

```bash
# Baseline .pt completo
python Benchmark/benchmark_placas.py --warmup 3 --pipeline --output Benchmark/benchmark_results

# Modelos quantizados ONNX INT8 seletivos em CPU
python Benchmark/benchmark_placas.py \
  --models-root Models/Exportados/onnx_int8_seletivo \
  --formato onnx \
  --presets M-N-M-M \
  --device cpu \
  --warmup 3 --pipeline --telemetria auto

# Jetson Orin Nano (TensorRT FP16/INT8 + tegrastats)
python Benchmark/benchmark_placas.py \
  --models-root Models/Exportados/trt_fp16 \
  --formato engine --presets M-N-M-M N-N-N-N --somente-disponiveis \
  --device 0 --warmup 3 --pipeline --telemetria tegrastats

# Raspberry Pi 5 (NCNN + vcgencmd)
python Benchmark/benchmark_placas.py \
  --models-root Models/Exportados/ncnn_fp16 \
  --formato ncnn --presets N-N-N-N --somente-disponiveis \
  --device cpu --warmup 3 --pipeline --telemetria vcgencmd
```

Opções principais do adaptador (`benchmark_placas.py`):

- `--models-root` / `--formato`: raiz e formato dos pesos (`pt`, `onnx`, `engine`, `ncnn`).
- `--presets` / `--somente-disponiveis`: seleciona presets (`S`, `N`, `M`, `L`, `X`, `M-N-M-M`, `N-N-N-N`, etc.) sem exigir toda a matriz 20 modelos.
- `--device` / `--imgsz-deteccao` / `--imgsz-classificacao` / `--imgsz-ocr`: propagação fiel para hardware e resolução por etapa, preservando `end2end=False, iou=0.25` no OCR individual.
- `--telemetria` / `--intervalo-telemetria`: coleta térmica/energética em thread daemon (`auto`, `tegrastats`, `vcgencmd`, `thermal_sysfs`, `off`).
- `--sem-modelos-individuais`: mede apenas `--pipeline`.

Também pode ser carregado pela interface neutra:

```powershell
python Benchmark/benchmark.py --adapter Benchmark/benchmark_placas.py --images Dataset/Test/1.jpg Dataset/Test/2.jpg --warmup 3 --repetitions 10 --pipeline --output Benchmark/benchmark_results
```

Nesse modo, o core carrega o adaptador, obtém os modelos individuais e, quando `--pipeline` é informado, obtém também as variantes completas.

## Saídas

Por padrão, o benchmark neutro gera:

- `raw_measurements.csv`: identificador, rodada, ordem, tempo e erro de cada execução;
- `summary.csv`: identificador, `n`, média, desvio padrão, mínimo, percentis (`p50_ms`, `p95_ms`, `p99_ms`), máximo e `fps`;
- `summary.json`: metadados do ambiente/duração (`metadata`), configuração, tamanho dos modelos em disco (`tamanhos_modelos_mb` / `tamanho_total_modelos_mb`), memória RAM/VRAM (`memoria`), telemetria (`telemetria_hardware`) e resultados consolidados (`results`).

Os resultados específicos históricos do projeto permanecem em `Benchmark/benchmark_results/`. Os arquivos incluem medições brutas, resumos, comparação YOLO/HSV e resultados end-to-end.

## Reutilização em outro projeto

Os arquivos autossuficientes e agnósticos de domínio que podem ser copiados diretamente para outro projeto de visão computacional são: `core.py`, `telemetria.py`, `benchmark.py`, `adapter_exemplo.py`, além dos testes `tests/test_core.py` e `tests/test_telemetria.py`.

Use `adapter_exemplo.py` como ponto de partida. No adaptador novo:

1. Carregue os modelos próprios do projeto.
2. Prepare a entrada esperada por cada modelo.
3. Implemente `criar_modelos_individuais(caminhos_imagens)`.
4. Implemente `criar_variantes_sistema(caminhos_imagens)` quando houver pipelines ou configurações completas a comparar.
5. Opcionalmente implemente `obter_caminhos_modelos()` retornando `{identificador: caminho}` para registrar tamanho em disco automaticamente em `summary.json`.
6. Execute o benchmark neutro com `--adapter` (e opcionalmente `--telemetria auto`).

O adaptador pode ser usado com PyTorch, TensorFlow, ONNX, Ultralytics ou qualquer framework que ofereça uma função executável sem argumentos. Esse requisito permite reutilizar warm-up, embaralhamento, estatísticas e exportação sem incorporar nomes ou caminhos específicos do novo projeto ao núcleo.

## Testes

Os testes da camada neutra estão em `tests/test_core.py` e podem ser executados com:

```powershell
python -m unittest Benchmark/tests/test_core.py -v
```

Eles verificam medição, captura de erros, medição resumida de modelos, medição de variantes e criação de CSV.

