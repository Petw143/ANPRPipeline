# Pipeline de Detecção e Leitura de Placas Veiculares

Sistema completo de reconhecimento óptico de caracteres (OCR) para detecção e leitura automática de placas veiculares brasileiras, utilizando modelos YOLOv8 personalizados. O pipeline é capaz de identificar e processar placas no padrão Mercosul e no padrão Antigo.

## Visão Geral

Este projeto implementa um pipeline modular de três etapas para processamento de imagens veiculares:

1. **Detecção e Validação**: Localiza a placa na imagem e valida sua posição em relação ao veículo
2. **Classificação**: Identifica o tipo de placa (Mercosul ou Antiga)
3. **Leitura de Caracteres**: Detecta, ordena e valida os caracteres da placa

## Funcionalidades

- Detecção automática de placas em imagens de veículos
- Validação de posicionamento (verificação se a placa está dentro do veículo)
- Classificação inteligente entre placas Mercosul e Antigas
- Leitura de caracteres com modelos específicos para cada tipo de placa
- Validação de formato por expressões regulares
- Processamento em lote de múltiplas imagens
- Relatórios detalhados com métricas de confiança
- Salvamento de crops para análise e debug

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
├── Functions/                          # Funções auxiliares
│   ├── crop_placa.py                  # Recorte da região da placa
│   ├── is_placa_dentro_do_carro.py    # Validação de posição
│   ├── ordenar_deteccoes_pox_x.py     # Ordenação de caracteres por coordenada X
│   └── validar_placa_mercosul.py      # Validação por regex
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
- Executa inferência com modelo de detecção de placas
- Identifica bounding boxes de placa e veículo
- Valida se a placa está posicionada dentro do veículo
- Extrai (crop) a região da placa

#### Etapa 2: Classificação
- Classifica a placa cropada usando modelo de classificação
- Determina se é padrão Mercosul ou Antigo
- Retorna confiança da classificação

#### Etapa 3: Leitura de Caracteres
- Seleciona modelo apropriado baseado no tipo de placa
- Detecta caracteres individuais
- Ordena caracteres por coordenada X (esquerda para direita)
- Valida formato usando expressões regulares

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
- Confiança média das detecções
- Relatório completo exportado em JSON (`resultados_pipeline.json`)

## Debug e Análise

As imagens cropadas das placas são automaticamente salvas no diretório `crops_placas/` quando o parâmetro `salvar_crop=True` é utilizado. Isso permite:

- Análise visual da qualidade do crop
- Verificação da entrada dos modelos de detecção de caracteres
- Debug de problemas de baixa confiança
- Validação da detecção de placas

## Tecnologias Utilizadas

- **Python 3.11**
- **Ultralytics YOLOv8**: Framework para detecção de objetos e classificação
- **OpenCV**: Processamento e manipulação de imagens
- **NumPy**: Operações numéricas e arrays

## Estrutura Modular

O código foi desenvolvido com arquitetura modular para facilitar manutenção e extensibilidade:

- **Funções independentes**: Cada etapa do pipeline é uma função separada
- **Reutilização**: Funções auxiliares em módulo dedicado
- **Configurabilidade**: Parâmetros ajustáveis para caminhos de modelos
- **Testabilidade**: Fácil teste de componentes individuais

## Contribuindo

Este projeto foi desenvolvido como parte de um TCC em Visão Computacional. Sugestões e melhorias são bem-vindas.

## Licença

Este projeto foi desenvolvido para fins educacionais e de pesquisa.

## Contato

Para dúvidas ou sugestões, abra uma issue no repositório.
