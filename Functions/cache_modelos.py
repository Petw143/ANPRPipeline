"""
Sistema de cache para modelos YOLO
Evita recarregar modelos a cada inferência
"""

import logging
from ultralytics import YOLO

# Cache global de modelos
_CACHE_MODELOS = {}

# NOTE: Quando migrar para YOLOv26, confirmar a assinatura/uso da API
# (por exemplo, parâmetros aceitos por `YOLO(...)`) — a chamada abaixo
# pode precisar ser atualizada. Mantenha este aviso para lembrar de
# revisar `Functions/cache_modelos.py` após atualizar a dependência.


def carregar_modelo_com_cache(caminho, task='detect'):
    """
    Carrega modelo YOLO apenas uma vez e mantém em cache global.
    Isso evita recarregar modelos a cada inferência (ganho de 60x em velocidade).
    
    Args:
        caminho (str): Caminho para o arquivo .pt do modelo
        task (str): 'detect' ou 'classify'
        
    Returns:
        YOLO: Modelo carregado (do cache ou recém-carregado)
    
    Example:
        >>> modelo = carregar_modelo_com_cache("Models/detection.pt")  # 1ª vez: lento
        >>> modelo = carregar_modelo_com_cache("Models/detection.pt")  # 2ª vez: instantâneo!
    """
    if caminho not in _CACHE_MODELOS:
        logging.info(f"Carregando modelo pela primeira vez: {caminho}")
        _CACHE_MODELOS[caminho] = YOLO(caminho, task=task)
        logging.info(f"Modelo carregado e armazenado em cache")
    
    return _CACHE_MODELOS[caminho]


def limpar_cache():
    """
    Limpa o cache de modelos (útil para liberar memória se necessário)
    """
    global _CACHE_MODELOS
    _CACHE_MODELOS.clear()
    logging.info("Cache de modelos limpo")


def listar_modelos_em_cache():
    """
    Retorna lista de modelos atualmente em cache
    
    Returns:
        list: Lista com caminhos dos modelos em cache
    """
    return list(_CACHE_MODELOS.keys())
