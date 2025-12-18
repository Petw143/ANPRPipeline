# Pipeline de Detecção e Leitura de Placas Veiculares

Sistema completo de reconhecimento óptico de caracteres (OCR) para detecção e leitura automática de placas veiculares brasileiras, utilizando modelos YOLOv8 personalizados. O pipeline é capaz de identificar e processar placas no padrão Mercosul e no padrão Antigo.

## Visão Geral

Este projeto implementa um pipeline modular de três etapas para processamento de imagens veiculares:

1. **Detecção e Validação**: Localiza a placa na imagem e valida sua posição em relação ao veículo
2. **Classificação**: Identifica o tipo de placa (Mercosul ou Antiga)
3. **Leitura de Caracteres**: Detecta, ordena e valida os caracteres da placa

## Funcionalidades

### Detecção e Reconhecimento
- Detecção automática de placas em imagens de veículos
- Validação de posicionamento (verificação se a placa está dentro do veículo)
- Classificação inteligente entre placas Mercosul e Antigas
- Leitura de caracteres com modelos específicos para cada tipo de placa
- Validação de formato por expressões regulares

### Otimizações de Performance
- **Cache de Modelos**: Sistema de cache global que mantém modelos YOLO na memória, reduzindo o tempo de carregamento em ~60x (de 3s para 50ms nas inferências subsequentes)
- **Upscaling Condicional**: Ampliação inteligente aplicada apenas quando necessário (crops < 200px ou confiança < 0.75), economizando 20-40ms por imagem
- **Correção de Perspectiva**: Corrige automaticamente placas inclinadas ou com distorção de ângulo usando transformação de perspectiva

### Melhoria de Qualidade
- Upscaling otimizado para resolução mínima de 320x100 pixels
- Sharpening (nitidez) para definição de bordas
- CLAHE (equalização adaptativa de histograma) para contraste
- Filtro bilateral para redução de ruído preservando bordas

### Análise e Validação
- **Validação com Tolerância**: Sistema de análise de confusões comuns de OCR (0↔O, 1↔I, 5↔S, 8↔B) para métricas e análise de dataset (não aceita placas inválidas em produção)
- Processamento em lote de múltiplas imagens
- Relatórios detalhados com métricas de confiança
- Salvamento de crops para análise e debug

### Debug e Desenvolvimento
- **Modo Debug de Pré-processamento**: Salva tanto o crop original quanto a imagem após todas as melhorias (correção de perspectiva, upscaling, sharpening, CLAHE)
- Comparação visual do antes/depois do pré-processamento
- Análise de estatísticas detalhadas com script `analisar_resultados.py`

## Arquitetura

### Modelos Utilizados

| Modelo | Função | Tipo |
|--------|--------|------|
| `number_plate_detection.pt` | Detecta placas e veículos | YOLOv8 Detection |
| `renavam_piv_classification.pt` | Classifica tipo de placa | YOLOv8 Classification |
| `best_piv_model.pt` | Detecta caracteres em placas Mercosul | YOLOv8 Detection |
| `renavam_characters_detection.pt` | Detecta caracteres em placas Antigas | YOLOv8 Detection |

### Estrutura do Projeto

```
Pipeline-Deteccao/
├── pipeline.py                         # Pipeline principal (modular)
├── main.py                             # Script de execução e testes
├── Functions/                          # Funções auxiliares (módulos)
│   ├── cache_modelos.py               # Sistema de cache de modelos YOLO
│   ├── corrigir_perspectiva.py        # Correção de perspectiva/inclinação
│   ├── crop_placa.py                  # Recorte da região da placa
│   ├── is_placa_dentro_do_carro.py    # Validação de posição
│   ├── melhorar_qualidade_placa.py    # Upscaling e melhoria de qualidade
│   ├── ordenar_deteccoes_pox_x.py     # Ordenação de caracteres por coordenada X
│   ├── validar_placa_mercosul.py      # Validação por regex
│   └── validar_placa_tolerancia.py    # Análise de confusões de OCR
├── Models/                             # Modelos YOLO treinados (.pt)
│   ├── number_plate_detection/
│   ├── piv_characters_detection/
│   ├── renavam_characters_detection/
│   └── renavam_piv_classification/
├── Dataset/Test/                       # Imagens para teste
├── crops_placas/                       # Crops salvos para debug
├── Notebooks/                          # Notebooks de treinamento
└── README.md
```

## Instalação

### Requisitos

- Python 3.11 ou superior
- CUDA (opcional, para aceleração GPU)

### Dependências

```bash
pip install ultralytics opencv-python numpy
```

## Uso

### Processamento de Imagem Única

```python
from pipeline import processar_placa

# Processar uma imagem
resultado = processar_placa(
    "caminho/para/imagem.jpg",
    salvar_crop=True
)

print(f"Placa detectada: {resultado['placa']}")
print(f"Tipo: {resultado['tipo']}")
print(f"Válida: {resultado['valida']}")
print(f"Confiança: {resultado['confianca']}")
```

### Processamento em Lote

Execute o script principal para processar múltiplas imagens:

```bash
python main.py
```

O script oferece três opções:
1. Processar todas as imagens do diretório `Dataset/Test`
2. Processar apenas as primeiras 10 imagens (teste rápido)
3. Processar uma imagem específica

### Formato de Saída

O pipeline retorna um dicionário com informações detalhadas:

```json
{
  "placa": "ABC1D23",
  "tipo": "mercosul",
  "valida": true,
  "confianca": {
    "deteccao_placa": 0.950,
    "classificacao": 0.880,
    "caracteres_media": 0.920
  },
  "coordenadas": {
    "placa_bbox": [x1, y1, x2, y2],
    "carro_bbox": [x1, y1, x2, y2]
  },
  "caracteres_detectados": 7,
  "timestamp": "2025-11-17 10:30:45",
  "crop_salvo": "crops_placas/image_crop_20251117_103045.jpg"
}
```

## Padrões de Placas Suportados

### Mercosul (Padrão Atual)
- **Carros**: LLL1L11 (exemplo: ABC1D23)
- **Motos**: LLL1L1L (exemplo: ABC1D2E)

### Antigas
- **Padrão**: LLL1111 (exemplo: ABC1234)

Onde:
- L = Letra (A-Z)
- 1 = Número (0-9)

## Detalhes Técnicos

### Pipeline de Processamento

#### Etapa 1: Detecção e Validação
- Carrega modelo de detecção (com cache para evitar recarregamento)
- Executa inferência com modelo de detecção de placas
- Identifica bounding boxes de placa e veículo
- Valida se a placa está posicionada dentro do veículo
- Extrai (crop) a região da placa

#### Etapa 2: Pré-processamento (Condicional)
- **Correção de Perspectiva**: Detecta contornos e aplica transformação de perspectiva se a placa estiver inclinada
- **Upscaling Condicional**: Aplica apenas se:
  - Crop menor que 200px de largura OU
  - Confiança da detecção menor que 0.75
- **Melhorias de Qualidade**: Upscaling para 320x100px, sharpening, CLAHE, filtro bilateral

#### Etapa 3: Classificação
- Carrega modelo de classificação (com cache)
- Classifica a placa cropada usando modelo de classificação
- Determina se é padrão Mercosul ou Antigo
- Retorna confiança da classificação

#### Etapa 4: Leitura de Caracteres
- Carrega modelo apropriado baseado no tipo de placa (com cache)
- Detecta caracteres individuais
- Ordena caracteres por coordenada X (esquerda para direita)
- Valida formato usando expressões regulares
- Opcionalmente analisa confusões de OCR para métricas (apenas para logging)

### Tratamento de Erros

O pipeline implementa tratamento robusto de exceções:

- `PlacaForaDoCarroException`: Placa detectada fora do veículo
- `ValueError`: Falha na detecção de placa ou veículo
- Erros gerais são capturados e registrados nos relatórios

### Métricas e Relatórios

Os resultados do processamento em lote incluem:

- Taxa de sucesso/falha
- Quantidade de placas válidas e inválidas
- Erros de detecção
- Placas fora do veículo
- Confiança média das detecções (detecção, classificação, caracteres)
- Análise de confusões de OCR (apenas para logging, não aceita placas inválidas)
- Relatório completo exportado em JSON (`resultados_pipeline.json`)

### Considerações Importantes

1. **Cache de Modelos**: Os modelos são carregados apenas uma vez por sessão. Para limpar o cache manualmente:
   ```python
   from Functions.cache_modelos import limpar_cache
   limpar_cache()
   ```

2. **Validação com Tolerância**: A função `validar_com_tolerancia()` é **APENAS para análise de métricas**. O pipeline sempre retorna `valida=False` para placas que não correspondem exatamente ao regex, mesmo que sejam "quase válidas".

3. **Upscaling Condicional**: Para desabilitar melhorias de qualidade (útil em benchmarks):
   ```python
   # Em pipeline.py, comentar a linha:
   # crop_img = aplicar_melhorias_condicionais(crop_img, conf_deteccao)
   ```

4. **NumPy 2.x**: O projeto usa `np.int32` em vez de `np.int0` (deprecated) para compatibilidade com NumPy 2.x

## Debug e Análise

As imagens cropadas das placas são automaticamente salvas no diretório `crops_placas/` quando o parâmetro `salvar_crop=True` é utilizado. Isso permite:

- Análise visual da qualidade do crop
- Verificação da entrada dos modelos de detecção de caracteres
- Debug de problemas de baixa confiança
- Validação da detecção de placas

## Performance

### Benchmarks

Com o sistema de cache implementado, o pipeline apresenta:

- **Primeira imagem processada**: ~3 segundos (carregamento inicial dos 3-4 modelos)
- **Imagens subsequentes**: ~50ms (modelos mantidos em memória)
- **Speedup do cache**: ~60x mais rápido após primeira inferência
- **Economia com upscaling condicional**: 20-40ms economizados quando não necessário

### Otimizações Aplicadas

1. **Cache Global de Modelos**: Mantém modelos YOLO carregados em `_CACHE_MODELOS` evitando recarregamento
2. **Processamento Condicional**: Aplicação seletiva de melhorias baseada em heurísticas
3. **Resolução Otimizada**: Upscaling para 320x100px (ideal para input YOLO de 640x640)

## Tecnologias Utilizadas

- **Python 3.11**
- **Ultralytics YOLOv8**: Framework para detecção de objetos e classificação
- **OpenCV**: Processamento e manipulação de imagens (warpPerspective, CLAHE, bilateral filter)
- **NumPy**: Operações numéricas, arrays e transformações geométricas

## Estrutura Modular

O código foi desenvolvido com arquitetura modular para facilitar manutenção e extensibilidade:

- **Funções independentes**: Cada etapa do pipeline é uma função separada no diretório `Functions/`
- **Reutilização**: Funções auxiliares em módulos dedicados com responsabilidades únicas
- **Configurabilidade**: Parâmetros ajustáveis para caminhos de modelos e thresholds de confiança
- **Testabilidade**: Fácil teste de componentes individuais
- **Separação de Concerns**: Pipeline principal ([pipeline.py](pipeline.py)) orquestra funções especializadas

### Módulos Principais

| Módulo | Responsabilidade | Quando Usar |
|--------|------------------|-------------|
| `cache_modelos.py` | Gerenciamento de cache de modelos YOLO | Sempre (automático) |
| `corrigir_perspectiva.py` | Correção de distorção angular | Placas inclinadas ou com perspectiva |
| `melhorar_qualidade_placa.py` | Upscaling e melhoria de contraste | Crops pequenos ou baixa confiança |
| `validar_placa_tolerancia.py` | Análise de confusões de OCR | Apenas para métricas/análise de dataset |
| `crop_placa.py` | Extração da região da placa | Sempre após detecção |
| `is_placa_dentro_do_carro.py` | Validação de posicionamento | Sempre após detecção |
| `ordenar_deteccoes_pox_x.py` | Ordenação de caracteres | Sempre após detecção de caracteres |
| `validar_placa_mercosul.py` | Validação regex (produção) | Sempre (validação final estrita) |

## Contribuindo

Este projeto foi desenvolvido como parte de um TCC em Visão Computacional. Sugestões e melhorias são bem-vindas.

## Licença

Este projeto foi desenvolvido para fins educacionais e de pesquisa.

## Contato

Para dúvidas ou sugestões, abra uma issue no repositório.
