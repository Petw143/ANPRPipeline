"""
Sistema de cache para modelos YOLO
Evita recarregar modelos a cada inferência
"""

import logging
import os
import sys
import webbrowser
from ultralytics import YOLO


DRIVE_MODELOS = "https://drive.google.com/drive/folders/18_1_04wjTSWAj4HdKcvf2p3_GFbkCViL?usp=sharing"


class ModelosNaoEncontradosError(FileNotFoundError):
    """Indica que um arquivo de modelo necessário não está disponível localmente."""


# Cache global de modelos
_CACHE_MODELOS = {}

# NOTE: Quando migrar para YOLOv26, confirmar a assinatura/uso da API
# (por exemplo, parâmetros aceitos por `YOLO(...)`) — a chamada abaixo
# pode precisar ser atualizada. Mantenha este aviso para lembrar de
# revisar `Functions/cache_modelos.py` após atualizar a dependência.


def carregar_modelo_com_cache(caminho, task='detect'):
    """
    Carrega modelo YOLO apenas uma vez e mantém em cache global.
    Isso evita recarregar modelos a cada inferência.
    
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
        if not os.path.isfile(caminho):
            mensagem = (
                "Não foi possível localizar os modelos do pipeline.\n"
                f"Arquivo necessário não encontrado: {os.path.abspath(caminho)}\n"
                "Todos os modelos podem ser encontrados no Drive:\n"
                f"{DRIVE_MODELOS}"
            )

            if sys.stdin.isatty():
                try:
                    resposta = input(
                        "Deseja abrir a pasta dos modelos no navegador agora? [S/n]: "
                    ).strip().lower()
                    if resposta in ("", "s", "sim", "y", "yes"):
                        webbrowser.open(DRIVE_MODELOS)
                except (EOFError, KeyboardInterrupt):
                    pass

            logging.error(mensagem)
            raise ModelosNaoEncontradosError(mensagem)

        logging.info(f"Carregando modelo pela primeira vez: {caminho}")
        _CACHE_MODELOS[caminho] = YOLO(caminho, task=task)
        logging.info("Modelo carregado e armazenado em cache")
    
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


def verificar_modelo(caminho):
    """
    Verifica se o modelo existe no caminho especificado.
    Lança uma exceção ModelosNaoEncontradosError se o modelo não for encontrado,
    com uma mensagem acionável para o usuário baixar o modelo do Google Drive.
    
    Args:
        caminho (str): Caminho para o arquivo .pt do modelo a ser verificado
    
    Raises:
        ModelosNaoEncontradosError: Se o modelo não for encontrado no caminho especificado
    """
    if not os.path.exists(caminho):
        mensagem_erro = f"Modelo não encontrado: {caminho}"
        acao_sugerida = f"Baixe o modelo necessário do Google Drive: {DRIVE_MODELOS}"
        logging.error(mensagem_erro)
        logging.info(acao_sugerida)

        if sys.stdin.isatty():
            try:
                resposta = input(
                    "Deseja abrir a pasta dos modelos no navegador agora? [S/n]: "
                ).strip().lower()
                if resposta in ("", "s", "sim", "y", "yes"):
                    webbrowser.open(DRIVE_MODELOS)
            except (EOFError, KeyboardInterrupt):
                pass

        raise ModelosNaoEncontradosError(mensagem_erro)
