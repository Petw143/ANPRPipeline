# Pipeline de Detecção e Leitura de Placas Veiculares

Sistema de reconhecimento automático de placas veiculares brasileiras com pipeline modular em Python, OpenCV e Ultralytics YOLO.

O projeto resolve, em sequência, quatro problemas principais:

1. localizar a placa e o veículo na imagem;
2. validar se a placa pertence ao carro;
3. classificar o padrão da placa;
4. ler os caracteres e validar o formato final.

O fluxo foi pensado para funcionar com os modelos antigos do projeto durante a transição, mas a direção final é concentrar tudo em YOLOv26.

## Instalação Rápida

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

O repositório versiona apenas os modelos Nano. O dataset e as pastas de saída geradas em execução, como `crops_debug/`, `crops_placas/` e `runs/`, ficam fora do versionamento.

## Resumo Executivo

Se você quiser entender o projeto em uma frase: o pipeline recebe uma imagem, detecta o carro e a placa, recorta a placa, aplica correções condicionais, classifica o tipo da placa, detecta os caracteres, monta a string final e valida se ela bate com o padrão esperado.

Os principais pontos do projeto são:

- cache de modelos para evitar recarregamento a cada inferência;
- pré-processamento condicional para não destruir crops bons;
- correção de perspectiva com fallback conservador;
- classificação por modelo ou por cor;
- validação rígida por regex na saída final;
- scripts auxiliares para análise de resultados e comparação de métodos.

## Fluxo Geral

```mermaid
flowchart TD
    A[Imagem de entrada] --> B[Detecção de placa e veículo]
    B --> C{Placa dentro do carro?}
    C -- não --> X[PlacaForaDoCarroException]
    C -- sim --> D[Crop da placa]
    D --> E[Correção de perspectiva condicional]
    E --> F[Melhorias de qualidade condicionais]
    F --> G{Classificação por cor ativada?}
    G -- sim --> H[Classificação por cor]
    H --> I{Confiança suficiente?}
    I -- sim --> J[Tipo final pela cor]
    I -- não --> K[Fallback para YOLO]
    G -- não --> K[Classificação YOLO]
    J --> L[Detecção dos caracteres]
    K --> L
    L --> M[Ordenação dos caracteres]
    M --> N[Validação por regex]
    N --> O[Resultado final]
```

## O Que O Pipeline Faz

### 1. Detecção e validação da placa

A função `detectar_e_validar_placa()` em [pipeline.py](pipeline.py) chama o modelo de detecção para localizar duas coisas:

- a bounding box da placa;
- a bounding box do carro.

Depois disso, o fluxo valida se a placa está contida dentro do veículo usando `is_placa_dentro_do_carro()`. Essa etapa existe para evitar falsos positivos em objetos parecidos com placas fora do contexto do carro.

Se a placa estiver fora do carro, o pipeline interrompe com `PlacaForaDoCarroException`.

### 2. Crop da placa

A função `crop_placa()` em [Functions/crop_placa.py](Functions/crop_placa.py) recorta a região da placa a partir da bbox detectada.

O crop foi deixado robusto para:

- imagens coloridas no formato `(H, W, C)`;
- imagens grayscale no formato `(H, W)`.

Isso evita quebra caso algum estágio passe imagem sem canais de cor.

### 3. Correção de perspectiva

A função `corrigir_perspectiva_placa()` em [Functions/corrigir_perspectiva.py](Functions/corrigir_perspectiva.py) tenta corrigir placas inclinadas.

Ela segue esta lógica:

- primeiro verifica rapidamente se há indício de inclinação;
- depois tenta encontrar contorno válido;
- só aplica warp se houver estrutura suficiente;
- se o crop estiver pobre, ruidoso ou sem borda confiável, retorna a imagem original.

O objetivo não é forçar correção em todo caso, e sim corrigir apenas quando isso tende a ajudar.

### 4. Melhoria de qualidade

A função `aplicar_melhorias_condicionais()` em [Functions/melhorar_qualidade_placa.py](Functions/melhorar_qualidade_placa.py) decide se deve melhorar o crop antes da leitura final.

O que ela faz quando necessário:

- upscaling;
- sharpening;
- CLAHE para contraste;
- filtro bilateral para reduzir ruído preservando bordas.

No projeto atual, o default do upscale foi ajustado para `640x640`, porque a ideia é evitar que placas muito pequenas virem borrão em vez de detalhe útil.

### 5. Classificação do tipo de placa

A etapa de classificação pode ocorrer de duas formas:

- pelo modelo YOLO de classificação;
- por análise de cor da faixa azul do Mercosul.

A função `classificar_tipo_placa()` usa o modelo de classificação.

A função `classificar_placa_por_cor()` em [Functions/classificar_placa_por_cor.py](Functions/classificar_placa_por_cor.py) usa uma heurística de cor em HSV para identificar a faixa azul superior das placas Mercosul.

Se a classificação por cor for ativada, o pipeline faz fallback para o modelo YOLO quando a confiança da cor não é suficiente.

### 6. Leitura dos caracteres

A função `detectar_e_ler_caracteres()` em [pipeline.py](pipeline.py) escolhe o modelo de caracteres com base no tipo da placa:

- Mercosul: modelo PIV;
- Antigo: modelo RENAVAM.

Depois disso, o pipeline:

- roda a inferência dos caracteres;
- converte a saída em JSON;
- chama `ordenar_deteccoes_por_x()`;
- monta a string final;
- valida a placa com regex.

Esse ponto é importante: a ordenação não é apenas por X puro. Para placas de duas linhas, a leitura precisa respeitar primeiro a linha de cima e depois a de baixo.

## Como a Ordenação Funciona

A função `ordenar_deteccoes_por_x()` em [Functions/ordenar_deteccoes_por_x.py](Functions/ordenar_deteccoes_por_x.py) faz a montagem da placa final a partir das detecções individuais.

Regras atuais:

- placas de uma linha: leitura da esquerda para a direita;
- placas de duas linhas: primeiro a linha superior, depois a inferior;
- dentro de cada linha: esquerda para a direita;
- a separação entre linhas usa agrupamento simples em `y`, com tolerância para pequenas inclinações.

Isso foi ajustado para o caso de moto Mercosul, cujo formato visual é em duas linhas, mas a sequência lógica continua sendo `LLLNLNN`.

## Padrões de Placa Aceitos

### Mercosul

Formato lógico esperado:

- `LLLNLNN`

Exemplo:

- `ABC1D23`

Leitura visual na moto:

- linha de cima: `LLL`
- linha de baixo: `NLNN`

### Antigo

Formato esperado:

- `LLLNNNN`

Exemplo:

- `ABC1234`

### Significado dos símbolos

- `L` = letra `A-Z`
- `N` = número `0-9`

## Validação de Placa

A validação final está em [Functions/validar_placa_mercosul.py](Functions/validar_placa_mercosul.py).

Essa função:

- normaliza a string para maiúsculas;
- compara com regex estrito;
- retorna a placa validada ou `False`.

Importante:

- a função `validar_placa()` é a validação final de produção;
- a função `validar_com_tolerancia()` em [Functions/validar_placa_tolerancia.py](Functions/validar_placa_tolerancia.py) existe apenas para logging e métricas;
- o pipeline não aceita uma correção “sugerida” como placa válida.

## Estrutura do Projeto

```text
Pipeline-Deteccao/
├── pipeline.py
├── main.py
├── README.md
├── Dataset/
│   └── Test/
├── Functions/
│   ├── cache_modelos.py
│   ├── classificar_placa_por_cor.py
│   ├── corrigir_perspectiva.py
│   ├── crop_placa.py
│   ├── is_placa_dentro_do_carro.py
│   ├── melhorar_qualidade_placa.py
│   ├── ordenar_deteccoes_por_x.py
│   ├── validar_placa_mercosul.py
│   └── validar_placa_tolerancia.py
├── Models/
│   ├── V8/
│   ├── V11/
│   └── V26/
├── crops_placas/
├── crops_debug/
├── Notebooks/
└── Test/
    ├── analisar_classificacao.py
    └── analisar_resultados.py
```

## Arquivos e Responsabilidades

### `pipeline.py`

É o orquestrador principal do sistema.

Funções principais:

- `detectar_e_validar_placa()`;
- `classificar_tipo_placa()`;
- `detectar_e_ler_caracteres()`;
- `processar_placa()`;
- `PlacaForaDoCarroException`.

Ele centraliza o fluxo de ponta a ponta.

### `main.py`

É a interface de teste manual do projeto.

Ele permite:

- processar todo o diretório `Dataset/Test`;
- processar apenas um subconjunto;
- processar uma imagem específica;
- ativar debug de pré-processamento;
- escolher classificação por modelo ou por cor.

### `Functions/cache_modelos.py`

Implementa cache global dos modelos YOLO.

Funções:

- `carregar_modelo_com_cache()`;
- `limpar_cache()`;
- `listar_modelos_em_cache()`.

O objetivo é evitar recarregar `.pt` a cada imagem.

Observação importante:

- há um aviso no código para lembrar a migração para YOLOv26;
- quando a troca definitiva acontecer, é prudente revisar a assinatura de `YOLO(...)`.

### `Functions/corrigir_perspectiva.py`

Corrige a inclinação da placa quando a geometria sugerir que isso vai ajudar.

Principais funções:

- `precisa_correcao_perspectiva()`;
- `corrigir_perspectiva_placa()`;
- `ordenar_pontos()`;
- `calcular_dimensoes_warp()`.

### `Functions/melhorar_qualidade_placa.py`

Aplica pré-processamento visual:

- `aplicar_melhorias_condicionais()`;
- `upscale_e_melhorar_contraste()`;
- `redimensionar_para_tamanho_fixo()`.

### `Functions/classificar_placa_por_cor.py`

Usa a faixa azul superior do Mercosul como sinal para classificação por cor.

Funções:

- `calcular_percentual_azul()`;
- `classificar_placa_por_cor()`.

### `Functions/ordenar_deteccoes_por_x.py`

Converte detecções individuais em uma string de leitura ordenada.

Isso é crítico para placas de duas linhas, como motos Mercosul.

### `Functions/validar_placa_mercosul.py`

Validação final via regex para Mercosul e padrão antigo.

### `Functions/validar_placa_tolerancia.py`

Ferramenta auxiliar para análise de erros comuns de OCR.

Não deve ser usada para aceitar placa inválida em produção.

### `Functions/crop_placa.py`

Recorta a região da placa a partir da bounding box detectada.

Foi deixada robusta para imagens coloridas e grayscale.

### `Functions/is_placa_dentro_do_carro.py`

Valida se a placa está contida na bbox do carro.

## Saída do Pipeline

`processar_placa()` retorna um dicionário com informações completas da inferência.

Exemplo resumido:

```json
{
  "placa": "ABC1D23",
  "tipo": "mercosul",
  "valida": true,
  "confianca": {
    "deteccao_placa": 0.95,
    "classificacao": 0.88,
    "caracteres_media": 0.92
  },
  "metodo_classificacao": "modelo",
  "coordenadas": {
    "placa_bbox": [x1, y1, x2, y2],
    "carro_bbox": [x1, y1, x2, y2]
  },
  "caracteres_detectados": 7,
  "timestamp": "2026-06-07 10:30:45",
  "crop_salvo": "crops_placas/...jpg",
  "debug_preprocessado": "crops_debug/...jpg",
  "debug_crop": "crops_debug/...jpg",
  "analise_ocr": {
    "foi_corrigida": false,
    "placa_sugerida": null
  }
}
```

Campos principais:

- `placa`: string final lida;
- `tipo`: `mercosul` ou `antigo`;
- `valida`: resultado da regex final;
- `confianca`: dicionário de confiança por etapa;
- `metodo_classificacao`: `modelo`, `cor` ou `modelo (fallback)`;
- `coordenadas`: bbox da placa e do carro;
- `caracteres_detectados`: quantidade de caracteres na leitura final;
- `crop_salvo`: caminho do crop original, quando habilitado;
- `debug_preprocessado`: crop após perspectiva + melhorias;
- `debug_crop`: crop original com overlay de debug;
- `analise_ocr`: anotação apenas analítica sobre possíveis confusões.

## Como Usar

### Processar uma imagem em código

```python
from pipeline import processar_placa

resultado = processar_placa(
    "Dataset/Test/010_jpeg_jpg.rf.56b9af1c2fd7867818b374fccedced72.jpg",
    salvar_crop=True,
    debug_preprocessamento=True,
    usar_classificacao_cor=False,
)

print(resultado["placa"])
print(resultado["tipo"])
print(resultado["valida"])
```

### Processar em lote

```bash
python main.py
```

O menu do `main.py` permite:

1. processar todas as imagens do `Dataset/Test`;
2. processar apenas as primeiras 10 imagens;
3. processar uma imagem específica;
4. processar com debug de pré-processamento.

## Debug e Artefatos Gerados

### `crops_placas/`

Guarda o crop bruto da placa, antes do pré-processamento.

Uso principal:

- inspecionar a qualidade do recorte;
- comparar entrada do OCR;
- revisar casos de baixa confiança.

### `crops_debug/`

Guarda imagens com overlay textual do estágio de processamento.

Normalmente há dois arquivos por imagem:

- crop original anotado;
- crop pré-processado anotado.

Isso ajuda a ver visualmente se perspectiva, upscale e contraste melhoraram ou pioraram o caso.

## Scripts de Análise

Na pasta `Test/` existem dois scripts de análise:

- `analisar_resultados.py`;
- `analisar_classificacao.py`.

Eles comparam resultados de experimentos e ajudam a entender:

- taxa de sucesso;
- quantas placas foram válidas;
- quantas ficaram vazias;
- quantas sofreram fallback;
- distribuição de confiança;
- diferenças entre abordagem por modelo e por cor.

Esses scripts esperam os JSONs gerados pelo pipeline e foram deixados mais tolerantes a mudanças de campos.

## Performance

O projeto usa cache de modelos para evitar carregamento repetido.

Com isso, o comportamento esperado é:

- primeira execução mais lenta, porque os modelos são carregados;
- execuções seguintes mais rápidas, porque os modelos ficam em memória.

O pré-processamento também é condicional:

- crops bons não sofrem alterações desnecessárias;
- crops pequenos ou de baixa confiança passam por mais tratamento;
- placas já boas tendem a seguir quase intactas.

## Tecnologias Utilizadas

- Python 3.11;
- Ultralytics YOLO;
- OpenCV;
- NumPy;
- JSON para persistência de resultados.

## Modelos Atualmente Referenciados

Os caminhos atuais do código ainda misturam modelos antigos e de transição.

Isso é intencional por enquanto.

Referências atuais mais comuns:

- detecção: `Models/V26/V26Nano/Nano_Dataset_Matheus_Car_Plate.pt`;
- classificação: `Models/V26/V26Nano/renavam_piv_classification.pt`;
- caracteres Mercosul: `Models/V26/V26Nano/Nano_MERCOSUL-NEW.pt`;
- caracteres antigo: `Models/V26/V26Nano/Nano_Plate_Characters_RENAVAM.pt`.

Quando a migração final para YOLOv26 estiver concluída, a documentação pode ser simplificada e os caminhos padronizados.

## Observações Importantes

1. `validar_com_tolerancia()` existe só para análise de métricas e logging.
2. O pipeline não deve aceitar correções sugeridas como placa válida.
3. A correção de perspectiva foi mantida conservadora para não deformar crops ruins.
4. A ordenação por leitura de moto foi ajustada para considerar duas linhas.
5. O projeto foi organizado para facilitar comparação entre abordagens e futuros testes com YOLOv26.

## Contribuindo

Este projeto nasceu de um TCC em Visão Computacional e segue em evolução.

Se você quiser contribuir, os pontos mais úteis costumam ser:

- melhorar a robustez da detecção;
- refinar a leitura dos caracteres;
- comparar modelos de diferentes versões;
- automatizar métricas de avaliação;
- consolidar a migração para YOLOv26.

## Licença

Este projeto é destinado a fins educacionais e de pesquisa.

## Contato

Para dúvidas ou sugestões, abra uma issue no repositório.
