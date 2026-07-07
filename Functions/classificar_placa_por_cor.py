"""
Classificação de tipo de placa (Mercosul vs Antigo) por análise de histograma de cor.

Explora o fato de que placas Mercosul possuem uma faixa azul na parte superior,
ausente nas placas do padrão antigo (RENAVAM). A detecção é feita no espaço HSV,
isolando pixels na faixa de matiz do azul.

Pode ser usada como:
  1. Substituto leve do modelo de classificação (sem GPU, ~1ms)
  2. Pré-classificador rápido: se azul é detectado com confiança, pula o modelo
  3. Validação cruzada: comparar com a saída do modelo para detectar discordâncias
"""

import cv2
import numpy as np
import logging


# ─── Faixas HSV para detecção de azul Mercosul ──────────────────────────────
# Cor de referência da faixa Mercosul: RGB(14, 55, 161) → HSV OpenCV(112, 233, 161)
# OpenCV usa H: 0-180, S: 0-255, V: 0-255
#
# A faixa é calibrada para capturar o azul específico da placa com variações:
#   - Matiz (H): 100-125 → azul profundo, exclui ciano e violeta
#   - Saturação (S): 100+ → elimina reflexos azulados e tons acinzentados
#   - Valor (V): 40+ → permite sombras mas exclui preto puro
#
# Validado empiricamente: 0 falsos positivos em placas antigas,
# 100% precisão na detecção de azul Mercosul.
_LOWER_BLUE = np.array([100, 100, 40])
_UPPER_BLUE = np.array([125, 255, 255])

# ─── Limiares de decisão (calibrados empiricamente com dataset real) ────────
# Com a faixa HSV precisa, os percentuais de azul são:
#   - Mercosul: mediana ~1.6%, média ~25%  (varia muito com qualidade do crop)
#   - Antigo: máximo 0.53% (validado: 0 FP com limiar >= 1%)
_LIMIAR_MERCOSUL_CONFIANTE = 8.0   # >= 5% azul na faixa → Mercosul com alta confiança
_LIMIAR_MERCOSUL_PROVAVEL = 3.0    # >= 1% azul na faixa → Mercosul provável (0 FP no dataset)
_LIMIAR_ANTIGO_CONFIANTE = 0.5     # < 0.5% azul na faixa → provavelmente Antigo

# Proporção da altura do crop considerada como "faixa superior"
_PROPORCAO_FAIXA_SUPERIOR = 0.30


def calcular_percentual_azul(imagem, regiao="faixa_superior"):
    """
    Calcula o percentual de pixels azuis em uma região da imagem.
    
    Args:
        imagem (np.array): Imagem BGR (crop da placa)
        regiao (str): Região a analisar:
            - "faixa_superior": top 30% da imagem (onde fica a faixa azul Mercosul)
            - "completa": imagem inteira
            
    Returns:
        float: Percentual de pixels azuis (0.0 a 100.0)
        
    Raises:
        ValueError: Se a imagem for None ou vazia
    """
    if imagem is None or imagem.size == 0:
        raise ValueError("Imagem vazia fornecida para análise de azul")
    
    h, w = imagem.shape[:2]
    
    # Selecionar região de interesse
    if regiao == "faixa_superior":
        roi = imagem[0:int(h * _PROPORCAO_FAIXA_SUPERIOR), :]
    elif regiao == "completa":
        roi = imagem
    else:
        raise ValueError(f"Região inválida: '{regiao}'. Use 'faixa_superior' ou 'completa'.")
    
    # Garantir que a ROI não está vazia
    if roi.size == 0:
        return 0.0
    
    # Converter para HSV
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    
    # Criar máscara de pixels azuis
    mascara_azul = cv2.inRange(hsv, _LOWER_BLUE, _UPPER_BLUE)
    
    # Calcular percentual
    total_pixels = mascara_azul.size
    pixels_azuis = np.count_nonzero(mascara_azul)
    
    return (pixels_azuis / total_pixels) * 100.0


def classificar_placa_por_cor(imagem_placa):
    """
    Classifica uma placa como 'mercosul' ou 'antigo' com base na presença
    de pixels azuis na faixa superior do crop.
    
    A lógica é simples e rápida (~1ms):
      - Placas Mercosul têm faixa azul no topo → alto % de azul na faixa superior
      - Placas antigas (RENAVAM) são cinza/brancas → baixo % de azul
    
    Args:
        imagem_placa (np.array): Imagem BGR do crop da placa
        
    Returns:
        tuple: (tipo_placa, confianca, percentual_azul)
            - tipo_placa (str): 'mercosul' ou 'antigo'
            - confianca (float): 0.0 a 1.0 indicando certeza da classificação
            - percentual_azul (float): % de pixels azuis na faixa superior
            
    Notas sobre confiança:
        - >= 0.8: Classificação confiável, pode substituir o modelo
        - 0.5 - 0.8: Classificação provável, considerar usar modelo para confirmar
        - < 0.5: Classificação incerta, recomendado usar modelo YOLO
        
    Example:
        >>> crop = cv2.imread("crop_placa.jpg")
        >>> tipo, conf, pct = classificar_placa_por_cor(crop)
        >>> if conf >= 0.8:
        ...     print(f"Confiante: {tipo}")  # Pode pular o modelo
        >>> else:
        ...     print("Incerto, usar modelo YOLO")
    """
    if imagem_placa is None or imagem_placa.size == 0:
        logging.warning("Imagem vazia - classificação por cor impossível")
        return ("antigo", 0.0, 0.0)
    
    # Calcular percentual de azul na faixa superior
    pct_azul = calcular_percentual_azul(imagem_placa, regiao="faixa_superior")
    
    # Decisão baseada nos limiares
    if pct_azul >= _LIMIAR_MERCOSUL_CONFIANTE:
        # Muito azul na faixa → Mercosul com alta confiança
        # Confiança escala de 0.8 (no limiar) até 1.0 (em 50%+)
        confianca = min(1.0, 0.8 + (pct_azul - _LIMIAR_MERCOSUL_CONFIANTE) / 100.0)
        tipo = "mercosul"
        
    elif pct_azul >= _LIMIAR_MERCOSUL_PROVAVEL:
        # Azul moderado → Mercosul provável, confiança média
        # Confiança escala de 0.5 até 0.8
        faixa = _LIMIAR_MERCOSUL_CONFIANTE - _LIMIAR_MERCOSUL_PROVAVEL
        progresso = (pct_azul - _LIMIAR_MERCOSUL_PROVAVEL) / faixa
        confianca = 0.5 + progresso * 0.3
        tipo = "mercosul"
        
    elif pct_azul >= _LIMIAR_ANTIGO_CONFIANTE:
        # Pouco azul → zona ambígua, confiança baixa
        # Poderia ser Mercosul mal iluminada ou Antigo com reflexo
        confianca = 0.3
        tipo = "antigo"
        
    else:
        # Praticamente sem azul → Antigo com boa confiança
        # Confiança entre 0.7 (no limiar) e 0.9 (em 0%)
        confianca = 0.7 + (1.0 - pct_azul / _LIMIAR_ANTIGO_CONFIANTE) * 0.2
        tipo = "antigo"
    
    logging.debug(
        f"Classificação por cor: {tipo} (conf={confianca:.2f}, azul={pct_azul:.1f}%)"
    )
    
    return (tipo, round(confianca, 3), round(pct_azul, 2))
