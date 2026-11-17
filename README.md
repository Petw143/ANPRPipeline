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
├── Benchmark/
│   ├── benchmark.py
│   ├── benchmark.md.md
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

O benchmark está em `Benchmark/benchmark.py`:

```powershell
python Benchmark/benchmark.py --warmup 3 --pipeline --output Benchmark/benchmark_results
```

O script:

- mede famílias de modelos de detecção, classificação, Mercosul e RENAVAM;
- avalia os tamanhos disponíveis em `Models/V26/`;
- compara o classificador YOLO com o método HSV;
- mede o tempo end-to-end do pipeline quando `--pipeline` é informado;
- usa imagens de `Dataset/Test/` e calcula estatísticas por configuração.

As opções principais são:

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

## Avaliação funcional

A avaliação usa os rótulos em `Dataset/dataset_rotulos.json` para comparar:

- placa prevista com placa esperada;
- padrão previsto com padrão esperado;
- acertos e erros de OCR;
- placas válidas e inválidas pelo regex;
- casos com placa fora do carro;
- erros gerais de detecção.

A exportação em `resultados_pipeline_modelo.json` é opcional e não ocorre automaticamente durante a execução normal.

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
