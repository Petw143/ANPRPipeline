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


# Cache global de modelos indexado por (caminho_absoluto, task)
_CACHE_MODELOS = {}


def _caminho_modelo_valido(caminho):
    """Aceita arquivo (.pt, .onnx, .engine, ...) ou diretório (ex.: *_ncnn_model)."""
    caminho_str = str(caminho)
    return os.path.isfile(caminho_str) or os.path.isdir(caminho_str)


def _chave_cache(caminho, task):
    """Normaliza a chave de cache para evitar colisões entre caminhos relativos e tarefas."""
    return (os.path.abspath(str(caminho)), str(task))


def _notificar_modelo_ausente(caminho, permitir_prompt=True):
    """Registra erro acionável e dispara ModelosNaoEncontradosError sem travar em modo headless."""
    caminho_str = str(caminho)
    mensagem = (
        "Não foi possível localizar os modelos do pipeline.\n"
        f"Arquivo ou diretório necessário não encontrado: {os.path.abspath(caminho_str)}\n"
        "Todos os modelos podem ser encontrados no Drive:\n"
        f"{DRIVE_MODELOS}"
    )

    modo_nao_interativo = os.environ.get("ANPR_NON_INTERACTIVE", "").strip().lower() in {"1", "true", "yes"}
    if permitir_prompt and not modo_nao_interativo and sys.stdin is not None and sys.stdin.isatty():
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


def carregar_modelo_com_cache(caminho, task='detect', permitir_prompt=True):
    """
    Carrega modelo YOLO apenas uma vez e mantém em cache global por (abspath, task).
    Suporta pesos em arquivo (.pt, .onnx, .engine) e em diretório (ex.: *_ncnn_model).

    Args:
        caminho (str | os.PathLike): Caminho para o arquivo ou diretório do modelo.
        task (str): Tarefa do modelo ('detect' ou 'classify').
        permitir_prompt (bool): Se False, não exibe prompt interativo quando ausente.

    Returns:
        YOLO: Modelo carregado (do cache ou recém-carregado).
    """
    chave = _chave_cache(caminho, task)
    if chave not in _CACHE_MODELOS:
        if not _caminho_modelo_valido(caminho):
            _notificar_modelo_ausente(caminho, permitir_prompt=permitir_prompt)

        caminho_str = str(caminho)
        logging.info(f"Carregando modelo pela primeira vez: {caminho_str} (task={task})")
        _CACHE_MODELOS[chave] = YOLO(caminho_str, task=task)
        logging.info("Modelo carregado e armazenado em cache")

    return _CACHE_MODELOS[chave]


def limpar_cache():
    """Limpa o cache de modelos (útil para liberar memória se necessário)."""
    global _CACHE_MODELOS
    _CACHE_MODELOS.clear()
    logging.info("Cache de modelos limpo")


def listar_modelos_em_cache():
    """Retorna lista de chaves (caminho_absoluto, task) atualmente em cache."""
    return list(_CACHE_MODELOS.keys())


def verificar_modelo(caminho, permitir_prompt=True):
    """
    Verifica se o modelo existe no caminho especificado (arquivo ou diretório).
    Lança ModelosNaoEncontradosError caso não seja encontrado.
    """
    if not _caminho_modelo_valido(caminho):
        _notificar_modelo_ausente(caminho, permitir_prompt=permitir_prompt)
