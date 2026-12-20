"""
Adaptador específico do pipeline de placas para a camada pública Benchmark/core.py.

Este módulo contém configurações, nomes de famílias, seleção multi-formato
(`.pt`, `.onnx`, `.engine`, `_ncnn_model`), métricas de tamanho/memória (RAM/VRAM)
e coleta não-bloqueante de telemetria térmica/energética para embarcados.
Os mecanismos neutros de medição, percentis e metadados ficam em `core.py` e
`telemetria.py`.
"""

import argparse
import csv
import gc
import json
import random
import statistics
import sys
import time
from pathlib import Path

BENCHMARK_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BENCHMARK_DIR.parent
for _caminho in (str(BENCHMARK_DIR), str(PROJECT_ROOT)):
    if _caminho not in sys.path:
        sys.path.insert(0, _caminho)

import cv2

from Functions.cache_modelos import carregar_modelo_com_cache, limpar_cache
from Functions.classificar_placa_por_cor import classificar_placa_por_cor
from pipeline import (
    IMGSZ_PADRAO_CLASSIFICACAO,
    IMGSZ_PADRAO_DETECCAO,
    IMGSZ_PADRAO_OCR,
    normalizar_formato_modelo,
    processar_placa,
    resolver_caminho_modelo_formato,
)

from core import _calcular_percentil, coletar_metadados_ambiente, sincronizar_dispositivo
from core import medir as medir_core
from telemetria import (
    ColetorTelemetriaHardware,
    calcular_tamanho_em_disco_mb,
    medir_memoria_processo,
    resetar_pico_vram,
)

MODELS_DIR = PROJECT_ROOT / "Models" / "V26"
DATASET_DIR = PROJECT_ROOT / "Dataset" / "Test"
OUTPUT_DIR = BENCHMARK_DIR / "benchmark_results"

NOMES_MODELOS = {
    "detection": "detection.pt",
    "mercosur": "mercosur.pt",
    "renavam": "renavam.pt",
    "classifier": "classification.pt",
}

TAREFAS_MODELOS = {
    "detection": "detect",
    "mercosur": "detect",
    "renavam": "detect",
    "classifier": "classify",
}

TAMANHOS = {
    "S": "V26Small",
    "N": "V26Nano",
    "M": "V26Medium",
    "L": "V26Large",
    "X": "V26ExtraLarge",
}

FAMILIAS = ("detection", "mercosur", "renavam", "classifier")
ORDEM_TAMANHOS = ("S", "N", "M", "L", "X")

CONFIGURACAO_FINAL = {
    "detection": "M",
    "classifier": "N",
    "mercosur": "M",
    "renavam": "M",
}

ORDEM_PIPELINE = (
    "S",
    "N",
    "M",
    "L",
    "X",
    "M-N-M-M",
)

SEED_BENCHMARK = 42

PIPELINE_RUNNER = processar_placa
HSV_CLASSIFIER = classificar_placa_por_cor

IMAGENS_PADRAO = [
    DATASET_DIR / f"{indice}.jpg"
    for indice in range(1, 11)
]


def _caminho_modelo_existe(caminho):
    p = Path(caminho)
    return p.is_file() or p.is_dir()


def obter_caminho_modelo(familia, tamanho, models_dir=None, formato="pt"):
    """Resolve o caminho de um modelo por família, sigla de tamanho, raiz e formato."""
    raiz = Path(models_dir) if models_dir is not None else MODELS_DIR
    caminho_pt = raiz / TAMANHOS[tamanho] / NOMES_MODELOS[familia]
    if formato is None:
        return caminho_pt
    return Path(resolver_caminho_modelo_formato(caminho_pt, formato))


def resolver_especificacao_preset(preset):
    """
    Converte um identificador de preset (`S`, `N`, `M`, `L`, `X` ou
    `DET-CLS-MERC-REN`, ex.: `M-N-M-M`) em dicionário por família do benchmark.
    """
    texto = str(preset).strip().upper()
    if texto in TAMANHOS:
        return {
            "detection": texto,
            "classifier": texto,
            "mercosur": texto,
            "renavam": texto,
        }

    partes = [p.strip() for p in texto.split("-") if p.strip()]
    if len(partes) != 4:
        raise ValueError(
            f"Preset inválido '{preset}'. Use uma sigla ({', '.join(ORDEM_TAMANHOS)}) "
            "ou 4 siglas separadas por '-' (ex.: M-N-M-M)."
        )

    for sigla in partes:
        if sigla not in TAMANHOS:
            raise ValueError(
                f"Sigla de tamanho inválida '{sigla}' no preset '{preset}'. "
                f"Válidas: {', '.join(ORDEM_TAMANHOS)}."
            )

    return {
        "detection": partes[0],
        "classifier": partes[1],
        "mercosur": partes[2],
        "renavam": partes[3],
    }


def caminhos_do_preset(preset, models_dir=None, formato="pt"):
    """Retorna os 4 caminhos resolvidos de um preset."""
    spec = resolver_especificacao_preset(preset)
    return {
        familia: obter_caminho_modelo(
            familia,
            tamanho,
            models_dir=models_dir,
            formato=formato,
        )
        for familia, tamanho in spec.items()
    }


def listar_pares_necessarios(presets):
    """Retorna lista ordenada e sem duplicatas de `(familia, tamanho)` para os presets."""
    pares = []
    vistos = set()
    for preset in presets:
        spec = resolver_especificacao_preset(preset)
        for familia in FAMILIAS:
            par = (familia, spec[familia])
            if par not in vistos:
                vistos.add(par)
                pares.append(par)
    return pares


def filtrar_presets_disponiveis(presets, models_dir=None, formato="pt"):
    """Retorna apenas os presets cujos 4 pesos existem em `models_dir`."""
    disponiveis = []
    for preset in presets:
        caminhos = caminhos_do_preset(preset, models_dir=models_dir, formato=formato)
        if all(_caminho_modelo_existe(p) for p in caminhos.values()):
            disponiveis.append(preset)
    return disponiveis


def _montar_kwargs_inferencia_individual(
    familia,
    device=None,
    imgsz_deteccao=IMGSZ_PADRAO_DETECCAO,
    imgsz_classificacao=IMGSZ_PADRAO_CLASSIFICACAO,
    imgsz_ocr=IMGSZ_PADRAO_OCR,
):
    """
    Monta kwargs fiéis à semântica de produção do pipeline para inferência isolada:
    OCR (`mercosur`, `renavam`) exige `nms=None, iou=0.25` (ramo one2many + NMS externo).
    """
    kwargs = {"verbose": False, "save": False}
    if familia in {"mercosur", "renavam"}:
        kwargs["nms"] = None
        kwargs["iou"] = 0.25
        if imgsz_ocr != IMGSZ_PADRAO_OCR:
            kwargs["imgsz"] = int(imgsz_ocr)
    elif familia == "detection":
        if imgsz_deteccao != IMGSZ_PADRAO_DETECCAO:
            kwargs["imgsz"] = int(imgsz_deteccao)
    elif familia == "classifier":
        if imgsz_classificacao != IMGSZ_PADRAO_CLASSIFICACAO:
            kwargs["imgsz"] = int(imgsz_classificacao)

    if device is not None:
        kwargs["device"] = device
    return kwargs


def sincronizar_cuda():
    sincronizar_dispositivo()


def medir(funcao):
    return medir_core(funcao)


def carregar_imagem(caminho):
    imagem = cv2.imread(str(caminho))
    if imagem is None:
        raise FileNotFoundError(f"Não foi possível carregar: {caminho}")
    return imagem


def preparar_entradas(
    caminho_imagem,
    models_dir=None,
    formato="pt",
    preset_base="M-N-M-M",
    device=None,
    imgsz_deteccao=IMGSZ_PADRAO_DETECCAO,
    imgsz_classificacao=IMGSZ_PADRAO_CLASSIFICACAO,
    imgsz_ocr=IMGSZ_PADRAO_OCR,
):
    caminhos = caminhos_do_preset(preset_base, models_dir=models_dir, formato=formato)
    kwargs = {
        "modelo_deteccao_path": str(caminhos["detection"]),
        "modelo_classificacao_path": str(caminhos["classifier"]),
        "modelo_piv_path": str(caminhos["mercosur"]),
        "modelo_renavam_path": str(caminhos["renavam"]),
        "modo_embarcado": True,
        "retornar_entradas_benchmark": True,
        "imgsz_deteccao": imgsz_deteccao,
        "imgsz_classificacao": imgsz_classificacao,
        "imgsz_ocr": imgsz_ocr,
    }
    if device is not None:
        kwargs["device"] = device

    resultado = PIPELINE_RUNNER(str(caminho_imagem), **kwargs)
    return {
        "original": resultado["_benchmark_imagem_original"],
        "crop": resultado["_benchmark_crop_processado"],
    }


def preparar_lista_imagens(
    caminhos_imagens,
    models_dir=None,
    formato="pt",
    preset_base="M-N-M-M",
    device=None,
    imgsz_deteccao=IMGSZ_PADRAO_DETECCAO,
    imgsz_classificacao=IMGSZ_PADRAO_CLASSIFICACAO,
    imgsz_ocr=IMGSZ_PADRAO_OCR,
):
    lista_imagens = []
    for caminho in caminhos_imagens:
        carregar_imagem(caminho)
        entradas = preparar_entradas(
            caminho,
            models_dir=models_dir,
            formato=formato,
            preset_base=preset_base,
            device=device,
            imgsz_deteccao=imgsz_deteccao,
            imgsz_classificacao=imgsz_classificacao,
            imgsz_ocr=imgsz_ocr,
        )
        lista_imagens.append((caminho.name, entradas))
    return lista_imagens


def carregar_modelos(models_dir=None, formato="pt", pares_modelo=None):
    """
    Carrega os modelos solicitados (por padrão, toda a matriz 4 famílias × 5 tamanhos).
    """
    if pares_modelo is None:
        pares_modelo = [
            (familia, tamanho)
            for familia in FAMILIAS
            for tamanho in ORDEM_TAMANHOS
        ]

    modelos = {familia: {} for familia in FAMILIAS}
    for familia, tamanho in pares_modelo:
        caminho = obter_caminho_modelo(
            familia,
            tamanho,
            models_dir=models_dir,
            formato=formato,
        )
        if not _caminho_modelo_existe(caminho):
            raise FileNotFoundError(f"Modelo não encontrado: {caminho}")
        modelos[familia][tamanho] = carregar_modelo_com_cache(
            str(caminho),
            task=TAREFAS_MODELOS[familia],
        )

    return modelos


def calcular_mapa_tamanhos_mb(
    pares_modelo=None,
    presets=None,
    models_dir=None,
    formato="pt",
):
    """Mapeia cada identificador (`familia_T`, `pipeline_<modo>_<preset>`) para tamanho em MiB."""
    mapa = {"HSV": 0.0}
    if pares_modelo is None:
        pares_modelo = [
            (familia, tamanho)
            for familia in FAMILIAS
            for tamanho in ORDEM_TAMANHOS
        ]

    for familia, tamanho in pares_modelo:
        caminho = obter_caminho_modelo(familia, tamanho, models_dir=models_dir, formato=formato)
        if _caminho_modelo_existe(caminho):
            mapa[f"{familia}_{tamanho}"] = calcular_tamanho_em_disco_mb([caminho])

    for preset in (presets or ORDEM_PIPELINE):
        caminhos = caminhos_do_preset(preset, models_dir=models_dir, formato=formato)
        tam_total = calcular_tamanho_em_disco_mb(caminhos.values())
        caminhos_sem_cls = [p for fam, p in caminhos.items() if fam != "classifier"]
        tam_sem_cls = calcular_tamanho_em_disco_mb(caminhos_sem_cls)
        mapa[f"pipeline_yolo_{preset}"] = tam_total
        mapa[f"pipeline_hsv_{preset}"] = tam_total
        mapa[f"pipeline_hsv_sem_cls_{preset}"] = tam_sem_cls

    return mapa


def entrada_do_modelo(familia, imagens):
    if familia == "detection":
        return imagens["original"]
    return imagens["crop"]


def fazer_warmup(
    modelos,
    lista_imagens,
    quantidade,
    device=None,
    imgsz_deteccao=IMGSZ_PADRAO_DETECCAO,
    imgsz_classificacao=IMGSZ_PADRAO_CLASSIFICACAO,
    imgsz_ocr=IMGSZ_PADRAO_OCR,
):
    if not lista_imagens or quantidade <= 0:
        return

    for indice in range(quantidade):
        _, imagens = lista_imagens[indice % len(lista_imagens)]
        for familia in FAMILIAS:
            kwargs = _montar_kwargs_inferencia_individual(
                familia,
                device=device,
                imgsz_deteccao=imgsz_deteccao,
                imgsz_classificacao=imgsz_classificacao,
                imgsz_ocr=imgsz_ocr,
            )
            for tamanho in ORDEM_TAMANHOS:
                modelo = modelos.get(familia, {}).get(tamanho)
                if modelo is None:
                    continue
                imagem = entrada_do_modelo(familia, imagens)
                medir(lambda modelo=modelo, imagem=imagem, kwargs=kwargs: modelo(imagem, **kwargs))

        medir(lambda imagens=imagens: HSV_CLASSIFIER(imagens["crop"]))


def medir_modelos(
    modelos,
    lista_imagens,
    device=None,
    imgsz_deteccao=IMGSZ_PADRAO_DETECCAO,
    imgsz_classificacao=IMGSZ_PADRAO_CLASSIFICACAO,
    imgsz_ocr=IMGSZ_PADRAO_OCR,
):
    """
    Mede modelos individuais carregados. Quando o classificador neural está presente
    para um tamanho, o classificador YOLO e o HSV são medidos em pares alternados.
    """
    resultados = []
    familias_sem_classifier = ("detection", "mercosur", "renavam")

    for rodada, (nome_imagem, imagens) in enumerate(lista_imagens, start=1):
        for tamanho in ORDEM_TAMANHOS:
            for familia in familias_sem_classifier:
                modelo = modelos.get(familia, {}).get(tamanho)
                if modelo is None:
                    continue
                imagem = entrada_do_modelo(familia, imagens)
                kwargs = _montar_kwargs_inferencia_individual(
                    familia,
                    device=device,
                    imgsz_deteccao=imgsz_deteccao,
                    imgsz_classificacao=imgsz_classificacao,
                    imgsz_ocr=imgsz_ocr,
                )
                tempo_ms, erro = medir(
                    lambda modelo=modelo, imagem=imagem, kwargs=kwargs: modelo(imagem, **kwargs)
                )
                resultados.append({
                    "tipo": "modelo",
                    "familia": familia,
                    "tamanho": tamanho,
                    "modelo": f"{familia}_{tamanho}",
                    "rodada": rodada,
                    "amostra": nome_imagem,
                    "tempo_ms": round(tempo_ms, 4),
                    "erro": erro,
                })

            modelo_cls = modelos.get("classifier", {}).get(tamanho)
            if modelo_cls is None:
                continue

            imagem_cls = entrada_do_modelo("classifier", imagens)
            kwargs_cls = _montar_kwargs_inferencia_individual(
                "classifier",
                device=device,
                imgsz_deteccao=imgsz_deteccao,
                imgsz_classificacao=imgsz_classificacao,
                imgsz_ocr=imgsz_ocr,
            )

            ordem_classificador = ("yolo", "hsv") if rodada % 2 == 1 else ("hsv", "yolo")
            for modo in ordem_classificador:
                if modo == "yolo":
                    tempo_ms, erro = medir(
                        lambda modelo=modelo_cls, imagem=imagem_cls, kwargs=kwargs_cls: modelo(imagem, **kwargs)
                    )
                    resultados.append({
                        "tipo": "modelo",
                        "familia": "classifier",
                        "tamanho": tamanho,
                        "modelo": f"classifier_{tamanho}",
                        "rodada": rodada,
                        "amostra": nome_imagem,
                        "tempo_ms": round(tempo_ms, 4),
                        "erro": erro,
                    })
                else:
                    tempo_ms, erro = medir(lambda imagens=imagens: HSV_CLASSIFIER(imagens["crop"]))
                    resultados.append({
                        "tipo": "HSV",
                        "familia": "classifier",
                        "tamanho": "",
                        "modelo": "HSV",
                        "rodada": rodada,
                        "amostra": nome_imagem,
                        "tempo_ms": round(tempo_ms, 4),
                        "erro": erro,
                    })

    return resultados


def executar_pipeline_preset(
    caminho_imagem,
    preset,
    models_dir=None,
    formato="pt",
    usar_classificacao_cor=False,
    device=None,
    imgsz_deteccao=IMGSZ_PADRAO_DETECCAO,
    imgsz_classificacao=IMGSZ_PADRAO_CLASSIFICACAO,
    imgsz_ocr=IMGSZ_PADRAO_OCR,
):
    caminhos = caminhos_do_preset(preset, models_dir=models_dir, formato=formato)
    kwargs = {
        "modelo_deteccao_path": str(caminhos["detection"]),
        "modelo_classificacao_path": str(caminhos["classifier"]),
        "modelo_piv_path": str(caminhos["mercosur"]),
        "modelo_renavam_path": str(caminhos["renavam"]),
        "usar_classificacao_cor": usar_classificacao_cor,
        "modo_embarcado": True,
        "retornar_entradas_benchmark": False,
        "imgsz_deteccao": imgsz_deteccao,
        "imgsz_classificacao": imgsz_classificacao,
        "imgsz_ocr": imgsz_ocr,
    }
    if device is not None:
        kwargs["device"] = device
    return PIPELINE_RUNNER(str(caminho_imagem), **kwargs)


def executar_pipeline(caminho_imagem, tamanho):
    return executar_pipeline_preset(caminho_imagem, tamanho, usar_classificacao_cor=False)


def executar_pipeline_hsv(caminho_imagem, tamanho):
    return executar_pipeline_preset(caminho_imagem, tamanho, usar_classificacao_cor=True)


def executar_pipeline_final(caminho_imagem):
    return executar_pipeline_preset(caminho_imagem, "M-N-M-M", usar_classificacao_cor=False)


def executar_pipeline_final_hsv(caminho_imagem):
    return executar_pipeline_preset(caminho_imagem, "M-N-M-M", usar_classificacao_cor=True)


MODOS_PIPELINE = {
    "S": {
        "yolo": lambda caminho: executar_pipeline(caminho, "S"),
        "hsv": lambda caminho: executar_pipeline_hsv(caminho, "S"),
    },
    "N": {
        "yolo": lambda caminho: executar_pipeline(caminho, "N"),
        "hsv": lambda caminho: executar_pipeline_hsv(caminho, "N"),
    },
    "M": {
        "yolo": lambda caminho: executar_pipeline(caminho, "M"),
        "hsv": lambda caminho: executar_pipeline_hsv(caminho, "M"),
    },
    "L": {
        "yolo": lambda caminho: executar_pipeline(caminho, "L"),
        "hsv": lambda caminho: executar_pipeline_hsv(caminho, "L"),
    },
    "X": {
        "yolo": lambda caminho: executar_pipeline(caminho, "X"),
        "hsv": lambda caminho: executar_pipeline_hsv(caminho, "X"),
    },
    "M-N-M-M": {
        "yolo": executar_pipeline_final,
        "hsv": executar_pipeline_final_hsv,
    },
}


def criar_modelos_individuais(caminhos_imagens):
    """Implementa o contrato neutro para medir os modelos específicos."""
    lista_imagens = preparar_lista_imagens(caminhos_imagens)
    modelos = carregar_modelos()
    executaveis = {}

    for familia in FAMILIAS:
        kwargs = _montar_kwargs_inferencia_individual(familia)
        for tamanho in ORDEM_TAMANHOS:
            indice = [0]

            def executar(
                familia=familia,
                tamanho=tamanho,
                modelos=modelos,
                indice=indice,
                kwargs=kwargs,
            ):
                _, imagens = lista_imagens[indice[0] % len(lista_imagens)]
                indice[0] += 1
                entrada = entrada_do_modelo(familia, imagens)
                return modelos[familia][tamanho](entrada, **kwargs)

            executaveis[f"{familia}_{tamanho}"] = executar

    return executaveis


def criar_variantes_sistema(caminhos_imagens):
    """Implementa o contrato neutro para medir variantes end-to-end."""
    caminhos = list(caminhos_imagens)
    variantes = {}

    for configuracao, modos in MODOS_PIPELINE.items():
        for modo, executar in modos.items():
            indice = [0]

            def executar_variante(executar=executar, indice=indice):
                caminho = caminhos[indice[0] % len(caminhos)]
                indice[0] += 1
                return executar(caminho)

            variantes[f"pipeline_{modo}_{configuracao}"] = executar_variante

    return variantes


def gerar_ordem_configuracoes(rodada, rng, presets=None):
    ordem = list(presets or ORDEM_PIPELINE)
    rng.shuffle(ordem)
    return ordem


def medir_pipeline(
    caminhos_imagens,
    warmup,
    seed=SEED_BENCHMARK,
    presets=None,
    models_dir=None,
    formato="pt",
    device=None,
    imgsz_deteccao=IMGSZ_PADRAO_DETECCAO,
    imgsz_classificacao=IMGSZ_PADRAO_CLASSIFICACAO,
    imgsz_ocr=IMGSZ_PADRAO_OCR,
):
    """
    Mede o pipeline end-to-end com ordem embaralhada de configurações e alternância YOLO/HSV.
    """
    resultados = []
    if not caminhos_imagens:
        return resultados

    presets_ativos = list(presets or ORDEM_PIPELINE)
    rng = random.Random(seed)

    for indice in range(warmup):
        caminho_warmup = caminhos_imagens[indice % len(caminhos_imagens)]
        ordem_warmup = gerar_ordem_configuracoes(indice + 1, rng, presets=presets_ativos)
        for preset in ordem_warmup:
            for usar_cor in (False, True):
                medir(
                    lambda c=caminho_warmup, p=preset, uc=usar_cor: executar_pipeline_preset(
                        c,
                        p,
                        models_dir=models_dir,
                        formato=formato,
                        usar_classificacao_cor=uc,
                        device=device,
                        imgsz_deteccao=imgsz_deteccao,
                        imgsz_classificacao=imgsz_classificacao,
                        imgsz_ocr=imgsz_ocr,
                    )
                )

    for rodada, caminho_imagem in enumerate(caminhos_imagens, start=1):
        ordem = gerar_ordem_configuracoes(rodada, rng, presets=presets_ativos)
        ordem_modos = ("yolo", "hsv") if rodada % 2 == 1 else ("hsv", "yolo")

        for preset in ordem:
            for modo in ordem_modos:
                resultado_execucao = {}

                def executar_e_capturar(c=caminho_imagem, p=preset, m=modo, dest=resultado_execucao):
                    dest["resultado"] = executar_pipeline_preset(
                        c,
                        p,
                        models_dir=models_dir,
                        formato=formato,
                        usar_classificacao_cor=(m == "hsv"),
                        device=device,
                        imgsz_deteccao=imgsz_deteccao,
                        imgsz_classificacao=imgsz_classificacao,
                        imgsz_ocr=imgsz_ocr,
                    )

                tempo_ms, erro = medir(executar_e_capturar)

                metodo_classificacao = ""
                if not erro and modo == "hsv":
                    resultado = resultado_execucao.get("resultado")
                    if isinstance(resultado, dict):
                        metodo_classificacao = resultado.get("metodo_classificacao", "")

                resultados.append({
                    "tipo": "pipeline",
                    "familia": "end_to_end",
                    "tamanho": preset,
                    "modelo": f"pipeline_{modo}_{preset}",
                    "rodada": rodada,
                    "amostra": caminho_imagem.name,
                    "ordem_configuracao": ordem.index(preset) + 1,
                    "ordem_modo": 1 if modo == ordem_modos[0] else 2,
                    "tempo_ms": round(tempo_ms, 4),
                    "metodo_classificacao": metodo_classificacao,
                    "erro": erro,
                })

    return resultados


def resumir(resultados, tamanhos_mb_mapa=None):
    """Consolida métricas por identificador com percentis (`p50`, `p95`, `p99`), `fps` e `tamanho_mb`."""
    grupos = {}
    for resultado in resultados:
        if resultado.get("erro"):
            continue
        chave = (
            resultado["tipo"],
            resultado["familia"],
            resultado["tamanho"],
            resultado["modelo"],
        )
        grupos.setdefault(chave, []).append(float(resultado["tempo_ms"]))

    mapa_tam = tamanhos_mb_mapa or {}
    resumo = []
    for chave, tempos in grupos.items():
        tipo, familia, tamanho, modelo = chave
        ordenados = sorted(tempos)
        media = statistics.mean(ordenados)
        fps = (1000.0 / media) if media > 0.0 else 0.0
        resumo.append({
            "tipo": tipo,
            "familia": familia,
            "tamanho": tamanho,
            "modelo": modelo,
            "n": len(ordenados),
            "media_ms": round(media, 4),
            "desvio_padrao_ms": round(statistics.stdev(ordenados), 4) if len(ordenados) > 1 else 0.0,
            "min_ms": round(ordenados[0], 4),
            "p50_ms": round(_calcular_percentil(ordenados, 50.0), 4),
            "p95_ms": round(_calcular_percentil(ordenados, 95.0), 4),
            "p99_ms": round(_calcular_percentil(ordenados, 99.0), 4),
            "max_ms": round(ordenados[-1], 4),
            "fps": round(fps, 2),
            "tamanho_mb": mapa_tam.get(modelo, ""),
        })

    return resumo


def comparar_pipeline_hsv_yolo(resumo, presets=None):
    yolo = {
        item["tamanho"]: item["media_ms"]
        for item in resumo
        if item["familia"] == "end_to_end" and item["modelo"].startswith("pipeline_yolo_")
    }
    hsv = {
        item["tamanho"]: item["media_ms"]
        for item in resumo
        if item["familia"] == "end_to_end" and item["modelo"].startswith("pipeline_hsv_")
    }

    comparacoes = []
    for tamanho in (presets or ORDEM_PIPELINE):
        if tamanho not in yolo or tamanho not in hsv:
            continue
        yolo_ms = yolo[tamanho]
        hsv_ms = hsv[tamanho]
        comparacoes.append({
            "tamanho": tamanho,
            "yolo_ms": yolo_ms,
            "hsv_ms": hsv_ms,
            "diferenca_ms": round(yolo_ms - hsv_ms, 4),
            "reducao_percentual": round((1 - hsv_ms / yolo_ms) * 100, 4) if yolo_ms else None,
        })
    return comparacoes


def comparar_hsv_yolo(resumo):
    hsv = next((item["media_ms"] for item in resumo if item["modelo"] == "HSV"), None)
    classificadores = [
        item for item in resumo
        if item["familia"] == "classifier" and item["modelo"] != "HSV"
    ]
    if hsv is None:
        return []

    return [
        {
            "tamanho": item["tamanho"],
            "yolo_ms": item["media_ms"],
            "hsv_ms": hsv,
            "diferenca_ms": round(item["media_ms"] - hsv, 4),
            "reducao_percentual": round((1 - hsv / item["media_ms"]) * 100, 4) if item["media_ms"] else None,
        }
        for item in classificadores
    ]


def resumir_fallback_hsv(resultados, presets=None):
    grupos = {}
    for resultado in resultados:
        if resultado["tipo"] != "pipeline" or not resultado["modelo"] or resultado.get("erro"):
            continue
        if not resultado["modelo"].startswith("pipeline_hsv_"):
            continue

        tamanho = resultado["tamanho"]
        metodo = resultado.get("metodo_classificacao", "")
        if metodo == "cor":
            chave = (tamanho, "HSV-only")
        elif metodo == "modelo (fallback)":
            chave = (tamanho, "fallback")
        else:
            chave = (tamanho, "desconhecido")
        grupos[chave] = grupos.get(chave, 0) + 1

    resumo = []
    for tamanho in (presets or ORDEM_PIPELINE):
        hsv_only = grupos.get((tamanho, "HSV-only"), 0)
        fallback = grupos.get((tamanho, "fallback"), 0)
        desconhecido = grupos.get((tamanho, "desconhecido"), 0)
        total = hsv_only + fallback + desconhecido
        if total == 0 and presets is not None:
            continue
        resumo.append({
            "tamanho": tamanho,
            "hsv_only": hsv_only,
            "fallback_yolo": fallback,
            "desconhecido": desconhecido,
            "total_hsv_execucoes": total,
            "percentual_hsv_only": round(100.0 * hsv_only / total, 2) if total else 0.0,
            "percentual_fallback": round(100.0 * fallback / total, 2) if total else 0.0,
        })
    return resumo


def salvar_csv(caminho, linhas, campos):
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with caminho.open("w", newline="", encoding="utf-8") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=campos, extrasaction="ignore")
        escritor.writeheader()
        escritor.writerows(linhas)


def criar_parser():
    parser = argparse.ArgumentParser(
        description="Benchmark multi-formato do ANPRPipeline com memória e telemetria."
    )
    parser.add_argument(
        "--images",
        type=Path,
        nargs="+",
        default=IMAGENS_PADRAO,
        help="Lista de imagens usadas no benchmark (padrão: 1.jpg..10.jpg).",
    )
    parser.add_argument("--warmup", type=int, default=3, help="Número de execuções de warm-up.")
    parser.add_argument("--pipeline", action="store_true", help="Também mede o pipeline end-to-end.")
    parser.add_argument("--sem-modelos-individuais", action="store_true", help="Pula medição dos modelos isolados.")
    parser.add_argument("--models-root", type=Path, default=MODELS_DIR, help="Diretório raiz das variantes (padrão: Models/V26).")
    parser.add_argument(
        "--formato",
        default="pt",
        choices=["pt", "onnx", "engine", "ncnn", ".pt", ".onnx", ".engine", "_ncnn_model"],
        help="Formato dos pesos avaliados (padrão: pt).",
    )
    parser.add_argument("--device", default=None, help="Dispositivo de inferência YOLO (ex.: cpu, 0).")
    parser.add_argument(
        "--presets",
        nargs="+",
        default=None,
        help="Presets avaliados (ex.: M-N-M-M N-N-N-N). Padrão: S N M L X M-N-M-M.",
    )
    parser.add_argument(
        "--somente-disponiveis",
        action="store_true",
        help="Filtra automaticamente apenas os presets disponíveis em --models-root.",
    )
    parser.add_argument("--imgsz-deteccao", type=int, default=IMGSZ_PADRAO_DETECCAO, help="Resolução de detecção (padrão: 640).")
    parser.add_argument("--imgsz-classificacao", type=int, default=IMGSZ_PADRAO_CLASSIFICACAO, help="Resolução do classificador (padrão: 320).")
    parser.add_argument("--imgsz-ocr", type=int, default=IMGSZ_PADRAO_OCR, help="Resolução de OCR (padrão: 640).")
    parser.add_argument(
        "--telemetria",
        default="auto",
        choices=["auto", "tegrastats", "vcgencmd", "thermal_sysfs", "off"],
        help="Backend de telemetria térmica/energética (padrão: auto).",
    )
    parser.add_argument("--intervalo-telemetria", type=float, default=1.0, help="Intervalo de amostragem em segundos (padrão: 1.0).")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR, help="Diretório dos resultados.")
    return parser


def main(argv=None):
    parser = criar_parser()
    args = parser.parse_args(argv)

    if len(args.images) < 1:
        parser.error("--images deve conter ao menos uma imagem.")
    if args.warmup < 0:
        parser.error("--warmup deve ser >= 0.")
    if args.sem_modelos_individuais and not args.pipeline:
        parser.error("--sem-modelos-individuais exige --pipeline.")

    formato_norm = normalizar_formato_modelo(args.formato)
    presets_solicitados = list(args.presets or ORDEM_PIPELINE)
    if args.somente_disponiveis:
        presets_ativos = filtrar_presets_disponiveis(presets_solicitados, models_dir=args.models_root, formato=formato_norm)
        if not presets_ativos:
            parser.error(f"Nenhum preset disponível em '{args.models_root}' no formato '{formato_norm}'.")
    else:
        presets_ativos = presets_solicitados

    if args.presets is None and not args.somente_disponiveis:
        pares_modelo = [
            (familia, tamanho)
            for familia in FAMILIAS
            for tamanho in ORDEM_TAMANHOS
        ]
    else:
        pares_modelo = listar_pares_necessarios(presets_ativos)

    args.output.mkdir(parents=True, exist_ok=True)
    inicio_benchmark = time.perf_counter()
    resetar_pico_vram()
    memoria_antes = medir_memoria_processo()

    print(
        f"Preparando as entradas reais do pipeline para {len(args.images)} imagem(ns) "
        f"(formato={formato_norm}, device={args.device or 'auto'}, presets={presets_ativos})..."
    )
    lista_imagens = preparar_lista_imagens(
        args.images,
        models_dir=args.models_root,
        formato=formato_norm,
        preset_base=presets_ativos[0],
        device=args.device,
        imgsz_deteccao=args.imgsz_deteccao,
        imgsz_classificacao=args.imgsz_classificacao,
        imgsz_ocr=args.imgsz_ocr,
    )

    tamanhos_mb_mapa = calcular_mapa_tamanhos_mb(
        pares_modelo=pares_modelo,
        presets=presets_ativos,
        models_dir=args.models_root,
        formato=formato_norm,
    )

    resultados = []
    with ColetorTelemetriaHardware(backend=args.telemetria, intervalo_s=args.intervalo_telemetria) as coletor:
        if not args.sem_modelos_individuais:
            print(f"Carregando {len(pares_modelo)} modelo(s)...")
            modelos = carregar_modelos(
                models_dir=args.models_root,
                formato=formato_norm,
                pares_modelo=pares_modelo,
            )
            print("Executando warm-up...")
            fazer_warmup(
                modelos,
                lista_imagens,
                args.warmup,
                device=args.device,
                imgsz_deteccao=args.imgsz_deteccao,
                imgsz_classificacao=args.imgsz_classificacao,
                imgsz_ocr=args.imgsz_ocr,
            )
            print(f"Medindo modelos individuais ({len(lista_imagens)} imagem(ns) por configuração)...")
            resultados.extend(
                medir_modelos(
                    modelos,
                    lista_imagens,
                    device=args.device,
                    imgsz_deteccao=args.imgsz_deteccao,
                    imgsz_classificacao=args.imgsz_classificacao,
                    imgsz_ocr=args.imgsz_ocr,
                )
            )

        if args.pipeline:
            print("Medindo pipeline end-to-end (ordem balanceada YOLO/HSV e configurações embaralhadas)...")
            resultados.extend(
                medir_pipeline(
                    args.images,
                    args.warmup,
                    seed=SEED_BENCHMARK,
                    presets=presets_ativos,
                    models_dir=args.models_root,
                    formato=formato_norm,
                    device=args.device,
                    imgsz_deteccao=args.imgsz_deteccao,
                    imgsz_classificacao=args.imgsz_classificacao,
                    imgsz_ocr=args.imgsz_ocr,
                )
            )

        telemetria_resumo = coletor.parar()

    memoria_depois = medir_memoria_processo()
    duracao_execucao_s = round(time.perf_counter() - inicio_benchmark, 3)

    resumo = resumir(resultados, tamanhos_mb_mapa=tamanhos_mb_mapa)
    comparacao = comparar_hsv_yolo(resumo)
    comparacao_pipeline = comparar_pipeline_hsv_yolo(resumo, presets=presets_ativos)
    fallback_hsv = resumir_fallback_hsv(resultados, presets=presets_ativos)

    salvar_csv(
        args.output / "raw_measurements.csv",
        resultados,
        [
            "tipo",
            "familia",
            "tamanho",
            "modelo",
            "rodada",
            "amostra",
            "ordem_configuracao",
            "ordem_modo",
            "tempo_ms",
            "metodo_classificacao",
            "erro",
        ],
    )
    salvar_csv(
        args.output / "summary.csv",
        resumo,
        [
            "tipo",
            "familia",
            "tamanho",
            "modelo",
            "n",
            "media_ms",
            "desvio_padrao_ms",
            "min_ms",
            "p50_ms",
            "p95_ms",
            "p99_ms",
            "max_ms",
            "fps",
            "tamanho_mb",
        ],
    )
    salvar_csv(
        args.output / "hsv_vs_yolo.csv",
        comparacao,
        ["tamanho", "yolo_ms", "hsv_ms", "diferenca_ms", "reducao_percentual"],
    )
    salvar_csv(
        args.output / "pipeline_hsv_vs_yolo.csv",
        comparacao_pipeline,
        ["tamanho", "yolo_ms", "hsv_ms", "diferenca_ms", "reducao_percentual"],
    )
    salvar_csv(
        args.output / "hsv_fallback_summary.csv",
        fallback_hsv,
        [
            "tamanho",
            "hsv_only",
            "fallback_yolo",
            "desconhecido",
            "total_hsv_execucoes",
            "percentual_hsv_only",
            "percentual_fallback",
        ],
    )

    metadados = coletar_metadados_ambiente()
    metadados.update({
        "duracao_execucao_s": duracao_execucao_s,
        "formato_modelo": formato_norm,
        "device": args.device or "auto",
        "models_dir": str(args.models_root),
        "presets_avaliados": presets_ativos,
        "resolucoes": {
            "deteccao": args.imgsz_deteccao,
            "classificacao": args.imgsz_classificacao,
            "ocr": args.imgsz_ocr,
        },
    })

    dados = {
        "metadata": metadados,
        "memoria": {
            "antes": memoria_antes,
            "depois": memoria_depois,
        },
        "telemetria_hardware": telemetria_resumo,
        "tamanhos_modelos_mb": tamanhos_mb_mapa,
        "images": [str(caminho) for caminho in args.images],
        "n_images": len(args.images),
        "crop": "gerado pelo pipeline em memória",
        "models_dir": str(args.models_root),
        "formato_modelo": formato_norm,
        "sizes": TAMANHOS,
        "model_files": NOMES_MODELOS,
        "measurements_per_configuration": len(args.images),
        "warmup": args.warmup,
        "interleaved": True,
        "order_balancing": True,
        "seed": SEED_BENCHMARK,
        "mode_order": "alternating_per_image",
        "pipeline_configuration_order": "shuffled_per_image",
        "model_count": len(pares_modelo),
        "pipeline_measured": args.pipeline,
        "pipeline_modes": ["yolo", "hsv"] if args.pipeline else [],
        "pipeline_configurations": {
            "homogeneous": list(ORDEM_TAMANHOS),
            "presets_ativos": presets_ativos,
            "final": "M-N-M-M",
            "final_configuration": CONFIGURACAO_FINAL,
        },
        "results": resumo,
        "hsv_vs_yolo_stage": comparacao,
        "pipeline_hsv_vs_yolo": comparacao_pipeline,
        "hsv_fallback_summary": fallback_hsv,
    }

    (args.output / "summary.json").write_text(
        json.dumps(dados, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print()
    print("Benchmark concluído.")
    print(f"Resultados: {args.output.resolve()}")

    limpar_cache()
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
