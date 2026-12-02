# Resultados Reprodutíveis dos Experimentos (`Benchmark/experimentos/`)

Este diretório armazena os resultados tabulares (`.csv`) e metadados científicos (`metadados.json`) gerados pelos benchmarks isolados em `Benchmark/experimentos/`, com rastreabilidade completa (data/hora, CPU, GPU, versões Python/PyTorch/Ultralytics, git commit, duração total da execução, objetivo, justificativa e metodologia) para uso direto no TCC e no artigo (`ACDSA/`).

## Experimentos já consolidados

| Pasta | Experimento | Script gerador | Arquivos gerados |
| :--- | :--- | :--- | :--- |
| `c4_01_resolucoes/` | Estudo empírico de resoluções `imgsz` por etapa (`172` imagens) | `Benchmark/experimentos/avaliar_resolucoes.py` | `geometria_crops.csv`, `sweep_classificacao.csv`, `sweep_ocr.csv`, `sweep_deteccao.csv`, `combinacoes_e2e.csv`, `metadados.json` |
| `c4_02_pareto/` | Fronteira de Pareto (`24` configs: `M/S/N × yolo/hsv × 640/416/320` × `172` imgs) | `Benchmark/experimentos/avaliar_pareto.py` | `pareto_resultados.csv`, `pareto_fronteira.csv`, `metadados.json` |
| `c5_03_yolo26_ocr/` | Comparativo controlado ANPRPipeline vs. YOLO26-OCR (`172` imagens) | `Benchmark/experimentos/comparar_yolo26_ocr.py` | `comparativo_resumo.csv`, `comparativo_por_imagem.csv`, `compatibilidade_exportacao.csv`, `metadados.json` |
| `cx_01_calibracao_int8/` | Comparativo `per_channel` e calibração `MinMax` vs. `Entropy` vs. `Percentile` (`172` imgs + *in-domain*) | `Benchmark/experimentos/avaliar_quantizacao_calibracao.py` | `calibracao_resumo_172.csv`, `fidelidade_indomain.csv`, `metadados.json` |
| `t6_04_limiar_hsv/` | Varredura do ponto ótimo do limiar HSV (`0,00`–`1,01`, `172` imgs) | `Benchmark/experimentos/avaliar_limiar_hsv.py` | `sweep_limiar_hsv.csv`, `distribuicao_hsv_por_imagem.csv`, `metadados.json` |

## Pendências planejadas (`[CX-02]` no `TODO.md`)

Os experimentos anteriores à padronização desta pasta — linha de base `.pt` FP32 (`[C2-02]`), comparativo de pré-processamento nos 20 crops de calibração (`[C3-01]`) e avaliação quantizada ONNX/TensorRT (`[C3-02]` + `[CX-01]`) — deverão ser consolidados aqui após reexecução com os futuros scripts/rodadas em GPU NVIDIA.
