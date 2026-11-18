"""
Adaptador específico do pipeline de placas para a camada pública Benchmark/core.py.

Este módulo contém configurações, nomes de famílias e integrações específicas
do projeto. Os mecanismos neutros de tempo, resumo e saída ficam em core.py.

Benchmark original:
Benchmark de desempenho dos 20 modelos do pipeline.

Familias:
    detection  -> detector de veículo/placa
    mercosur    -> detector de caracteres Mercosul
    renavam     -> detector de caracteres RENAVAM
    classifier  -> classificador Mercosul/RENAVAM

Cada família possui cinco tamanhos: S, N, M, L e X.

O benchmark carrega os modelos uma vez, faz warm-up e executa 10
medições por configuração quando 10 imagens são fornecidas.

Para reduzir efeitos de ordem, temperatura, clock e outros fatores
temporais da GPU:
    - classificadores YOLO e HSV são medidos em pares adjacentes;
    - a ordem YOLO/HSV alterna entre imagens;
    - a ordem das configurações do pipeline é embaralhada por imagem,
      usando uma seed fixa para reprodutibilidade.

Configurações homogêneas do pipeline:
    S -> S-S-S-S
    N -> N-N-N-N
    M -> M-M-M-M
    L -> L-L-L-L
    X -> X-X-X-X

Configuração final:
    M-N-M-M
    detection  -> M
    classifier -> N
    mercosur   -> M
    renavam    -> M
"""

import argparse
import csv
import gc
import json
import random
import statistics
import time
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2

from Functions.cache_modelos import carregar_modelo_com_cache, limpar_cache
from Functions.classificar_placa_por_cor import classificar_placa_por_cor
from pipeline import processar_placa

from core import medir as medir_core
from core import sincronizar_dispositivo


MODELS_DIR = PROJECT_ROOT / "Models" / "V26"
DATASET_DIR = PROJECT_ROOT / "Dataset" / "Test"
OUTPUT_DIR = PROJECT_ROOT / "Benchmark" / "benchmark_results"

NOMES_MODELOS = {
    "detection": "detection.pt",
    "mercosur": "mercosur.pt",
    "renavam": "renavam.pt",
    "classifier": "classification.pt",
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

# Adapte estas duas funções ao projeto que utilizar este script.
# Mantê-las separadas facilita reutilizar o restante do benchmark.
PIPELINE_RUNNER = processar_placa
HSV_CLASSIFIER = classificar_placa_por_cor

IMAGENS_PADRAO = [
    DATASET_DIR / f"{indice}.jpg"
    for indice in range(1, 11)
]


def obter_caminho_modelo(familia, tamanho):
    return MODELS_DIR / TAMANHOS[tamanho] / NOMES_MODELOS[familia]


def sincronizar_cuda():
    sincronizar_dispositivo()


def medir(funcao):
    return medir_core(funcao)


def carregar_imagem(caminho):
    imagem = cv2.imread(str(caminho))

    if imagem is None:
        raise FileNotFoundError(
            f"Não foi possível carregar: {caminho}"
        )

    return imagem


def preparar_entradas(caminho_imagem):
    resultado = PIPELINE_RUNNER(
        str(caminho_imagem),
        salvar_resultados_yolo=False,
        retornar_entradas_benchmark=True,
    )

    return {
        "original": resultado["_benchmark_imagem_original"],
        "crop": resultado["_benchmark_crop_processado"],
    }


def preparar_lista_imagens(caminhos_imagens):
    lista_imagens = []

    for caminho in caminhos_imagens:
        carregar_imagem(caminho)
        entradas = preparar_entradas(caminho)

        lista_imagens.append(
            (caminho.name, entradas)
        )

    return lista_imagens


def carregar_modelos():
    tarefas = {
        "detection": "detect",
        "mercosur": "detect",
        "renavam": "detect",
        "classifier": "classify",
    }

    modelos = {}

    for familia in FAMILIAS:
        modelos[familia] = {}

        for tamanho in ORDEM_TAMANHOS:
            caminho = obter_caminho_modelo(
                familia,
                tamanho,
            )

            if not caminho.is_file():
                raise FileNotFoundError(
                    f"Modelo não encontrado: {caminho}"
                )

            modelos[familia][tamanho] = carregar_modelo_com_cache(
                str(caminho),
                task=tarefas[familia],
            )

    return modelos


def entrada_do_modelo(familia, imagens):
    if familia == "detection":
        return imagens["original"]

    return imagens["crop"]


def fazer_warmup(modelos, lista_imagens, quantidade):
    if not lista_imagens:
        return

    for indice in range(quantidade):
        _, imagens = lista_imagens[
            indice % len(lista_imagens)
        ]

        for tamanho in ORDEM_TAMANHOS:
            for familia in FAMILIAS:
                modelo = modelos[familia][tamanho]
                imagem = entrada_do_modelo(
                    familia,
                    imagens,
                )

                medir(
                    lambda modelo=modelo, imagem=imagem:
                    modelo(
                        imagem,
                        verbose=False,
                        save=False,
                    )
                )

        medir(
            lambda imagens=imagens:
            HSV_CLASSIFIER(
                imagens["crop"]
            )
        )


def medir_modelos(modelos, lista_imagens):
    """
    Mede os 20 modelos.

    Para cada imagem e tamanho, o classificador YOLO e o HSV são medidos
    imediatamente um após o outro, com a ordem alternada entre imagens.
    Os demais modelos permanecem no benchmark e são medidos uma vez por
    imagem/configuração.
    """
    resultados = []

    familias_sem_classifier = (
        "detection",
        "mercosur",
        "renavam",
    )

    for rodada, (
        nome_imagem,
        imagens,
    ) in enumerate(
        lista_imagens,
        start=1,
    ):
        for tamanho in ORDEM_TAMANHOS:
            for familia in familias_sem_classifier:
                modelo = modelos[familia][tamanho]
                imagem = entrada_do_modelo(
                    familia,
                    imagens,
                )

                tempo_ms, erro = medir(
                    lambda modelo=modelo, imagem=imagem:
                    modelo(
                        imagem,
                        verbose=False,
                        save=False,
                    )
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

            modelo = modelos["classifier"][tamanho]
            imagem = entrada_do_modelo("classifier", imagens)

            if rodada % 2 == 1:
                ordem_classificador = ("yolo", "hsv")
            else:
                ordem_classificador = ("hsv", "yolo")

            for modo in ordem_classificador:
                if modo == "yolo":
                    tempo_ms, erro = medir(
                        lambda modelo=modelo, imagem=imagem:
                        modelo(
                            imagem,
                            verbose=False,
                            save=False,
                        )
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
                    tempo_ms, erro = medir(
                        lambda imagens=imagens:
                        HSV_CLASSIFIER(
                            imagens["crop"]
                        )
                    )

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


def executar_pipeline(caminho_imagem, tamanho):
    return PIPELINE_RUNNER(
        str(caminho_imagem),
        modelo_deteccao_path=str(
            obter_caminho_modelo(
                "detection",
                tamanho,
            )
        ),
        modelo_classificacao_path=str(
            obter_caminho_modelo(
                "classifier",
                tamanho,
            )
        ),
        modelo_piv_path=str(
            obter_caminho_modelo(
                "mercosur",
                tamanho,
            )
        ),
        modelo_renavam_path=str(
            obter_caminho_modelo(
                "renavam",
                tamanho,
            )
        ),
        salvar_resultados_yolo=False,
        retornar_entradas_benchmark=False,
    )


def executar_pipeline_hsv(caminho_imagem, tamanho):
    return PIPELINE_RUNNER(
        str(caminho_imagem),
        modelo_deteccao_path=str(
            obter_caminho_modelo(
                "detection",
                tamanho,
            )
        ),
        modelo_classificacao_path=str(
            obter_caminho_modelo(
                "classifier",
                tamanho,
            )
        ),
        modelo_piv_path=str(
            obter_caminho_modelo(
                "mercosur",
                tamanho,
            )
        ),
        modelo_renavam_path=str(
            obter_caminho_modelo(
                "renavam",
                tamanho,
            )
        ),
        usar_classificacao_cor=True,
        salvar_resultados_yolo=False,
        retornar_entradas_benchmark=False,
    )


def executar_pipeline_final(caminho_imagem):
    return PIPELINE_RUNNER(
        str(caminho_imagem),
        modelo_deteccao_path=str(
            obter_caminho_modelo(
                "detection",
                CONFIGURACAO_FINAL["detection"],
            )
        ),
        modelo_classificacao_path=str(
            obter_caminho_modelo(
                "classifier",
                CONFIGURACAO_FINAL["classifier"],
            )
        ),
        modelo_piv_path=str(
            obter_caminho_modelo(
                "mercosur",
                CONFIGURACAO_FINAL["mercosur"],
            )
        ),
        modelo_renavam_path=str(
            obter_caminho_modelo(
                "renavam",
                CONFIGURACAO_FINAL["renavam"],
            )
        ),
        salvar_resultados_yolo=False,
        retornar_entradas_benchmark=False,
    )


def executar_pipeline_final_hsv(caminho_imagem):
    return PIPELINE_RUNNER(
        str(caminho_imagem),
        modelo_deteccao_path=str(
            obter_caminho_modelo(
                "detection",
                CONFIGURACAO_FINAL["detection"],
            )
        ),
        modelo_classificacao_path=str(
            obter_caminho_modelo(
                "classifier",
                CONFIGURACAO_FINAL["classifier"],
            )
        ),
        modelo_piv_path=str(
            obter_caminho_modelo(
                "mercosur",
                CONFIGURACAO_FINAL["mercosur"],
            )
        ),
        modelo_renavam_path=str(
            obter_caminho_modelo(
                "renavam",
                CONFIGURACAO_FINAL["renavam"],
            )
        ),
        usar_classificacao_cor=True,
        salvar_resultados_yolo=False,
        retornar_entradas_benchmark=False,
    )


def criar_modelos_individuais(caminhos_imagens):
    """Implementa o contrato neutro para medir os modelos específicos."""
    lista_imagens = preparar_lista_imagens(caminhos_imagens)
    modelos = carregar_modelos()
    executaveis = {}

    for familia in FAMILIAS:
        for tamanho in ORDEM_TAMANHOS:
            indice = [0]

            def executar(
                familia=familia,
                tamanho=tamanho,
                modelos=modelos,
                indice=indice,
            ):
                _, imagens = lista_imagens[indice[0] % len(lista_imagens)]
                indice[0] += 1
                entrada = entrada_do_modelo(familia, imagens)
                return modelos[familia][tamanho](
                    entrada,
                    verbose=False,
                    save=False,
                )

            executaveis[f"{familia}_{tamanho}"] = executar

    return executaveis


def criar_variantes_sistema(caminhos_imagens):
    """Implementa o contrato neutro para medir variantes end-to-end."""
    caminhos = list(caminhos_imagens)
    variantes = {}

    for configuracao, modos in MODOS_PIPELINE.items():
        for modo, executar in modos.items():
            indice = [0]

            def executar_variante(
                executar=executar,
                indice=indice,
            ):
                caminho = caminhos[indice[0] % len(caminhos)]
                indice[0] += 1
                return executar(caminho)

            variantes[f"pipeline_{modo}_{configuracao}"] = executar_variante

    return variantes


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


def gerar_ordem_configuracoes(rodada, rng):
    ordem = list(ORDEM_PIPELINE)
    rng.shuffle(ordem)
    return ordem


def medir_pipeline(caminhos_imagens, warmup, seed=SEED_BENCHMARK):
    """
    Mede o pipeline end-to-end.

    A ordem das seis configurações é embaralhada independentemente em
    cada imagem usando uma seed fixa. A ordem do par YOLO/HSV alterna
    entre imagens:

        imagem 1: YOLO -> HSV
        imagem 2: HSV  -> YOLO
        imagem 3: YOLO -> HSV
        ...

    Isso evita manter uma configuração ou um modo sempre no mesmo ponto
    temporal do benchmark e reduz o efeito de deriva térmica/clock da GPU.
    """
    resultados = []

    if not caminhos_imagens:
        return resultados

    rng = random.Random(seed)

    for indice in range(warmup):
        caminho_warmup = caminhos_imagens[
            indice % len(caminhos_imagens)
        ]

        ordem_warmup = gerar_ordem_configuracoes(
            indice + 1,
            rng,
        )

        for tamanho in ordem_warmup:
            executar = MODOS_PIPELINE[tamanho]["yolo"]
            medir(
                lambda caminho=caminho_warmup,
                executar=executar:
                executar(caminho)
            )

            executar = MODOS_PIPELINE[tamanho]["hsv"]
            medir(
                lambda caminho=caminho_warmup,
                executar=executar:
                executar(caminho)
            )

    for rodada, caminho_imagem in enumerate(
        caminhos_imagens,
        start=1,
    ):
        ordem = gerar_ordem_configuracoes(
            rodada,
            rng,
        )

        if rodada % 2 == 1:
            ordem_modos = ("yolo", "hsv")
        else:
            ordem_modos = ("hsv", "yolo")

        for tamanho in ordem:
            for modo in ordem_modos:
                executar = MODOS_PIPELINE[tamanho][modo]
                resultado_execucao = {}

                def executar_e_capturar():
                    resultado_execucao["resultado"] = executar(caminho_imagem)

                tempo_ms, erro = medir(
                    executar_e_capturar
                )

                metodo_classificacao = ""
                if not erro and modo == "hsv":
                    resultado = resultado_execucao.get("resultado")
                    if isinstance(resultado, dict):
                        metodo_classificacao = resultado.get(
                            "metodo_classificacao",
                            ""
                        )

                resultados.append({
                    "tipo": "pipeline",
                    "familia": "end_to_end",
                    "tamanho": tamanho,
                    "modelo": f"pipeline_{modo}_{tamanho}",
                    "rodada": rodada,
                    "amostra": caminho_imagem.name,
                    "ordem_configuracao": ordem.index(tamanho) + 1,
                    "ordem_modo": 1 if modo == ordem_modos[0] else 2,
                    "tempo_ms": round(tempo_ms, 4),
                    "metodo_classificacao": metodo_classificacao,
                    "erro": erro,
                })

    return resultados


def resumir(resultados):
    grupos = {}

    for resultado in resultados:
        if resultado["erro"]:
            continue

        chave = (
            resultado["tipo"],
            resultado["familia"],
            resultado["tamanho"],
            resultado["modelo"],
        )

        grupos.setdefault(
            chave,
            [],
        ).append(
            float(resultado["tempo_ms"])
        )

    resumo = []

    for chave, tempos in grupos.items():
        tipo, familia, tamanho, modelo = chave

        resumo.append({
            "tipo": tipo,
            "familia": familia,
            "tamanho": tamanho,
            "modelo": modelo,
            "n": len(tempos),
            "media_ms": round(
                statistics.mean(tempos),
                4,
            ),
            "desvio_padrao_ms": round(
                statistics.stdev(tempos),
                4,
            ) if len(tempos) > 1 else 0.0,
            "min_ms": round(
                min(tempos),
                4,
            ),
            "max_ms": round(
                max(tempos),
                4,
            ),
        })

    return resumo


def comparar_pipeline_hsv_yolo(resumo):
    yolo = {
        item["tamanho"]: item["media_ms"]
        for item in resumo
        if item["familia"] == "end_to_end"
        and item["modelo"].startswith("pipeline_yolo_")
    }

    hsv = {
        item["tamanho"]: item["media_ms"]
        for item in resumo
        if item["familia"] == "end_to_end"
        and item["modelo"].startswith("pipeline_hsv_")
    }

    comparacoes = []

    for tamanho in ORDEM_PIPELINE:
        if tamanho not in yolo or tamanho not in hsv:
            continue

        yolo_ms = yolo[tamanho]
        hsv_ms = hsv[tamanho]

        comparacoes.append({
            "tamanho": tamanho,
            "yolo_ms": yolo_ms,
            "hsv_ms": hsv_ms,
            "diferenca_ms": round(
                yolo_ms - hsv_ms,
                4,
            ),
            "reducao_percentual": round(
                (1 - hsv_ms / yolo_ms) * 100,
                4,
            ) if yolo_ms else None,
        })

    return comparacoes


def comparar_hsv_yolo(resumo):
    hsv = next(
        (
            item["media_ms"]
            for item in resumo
            if item["modelo"] == "HSV"
        ),
        None,
    )

    classificadores = [
        item
        for item in resumo
        if item["familia"] == "classifier"
        and item["modelo"] != "HSV"
    ]

    if hsv is None:
        return []

    comparacoes = []

    for item in classificadores:
        yolo = item["media_ms"]

        comparacoes.append({
            "tamanho": item["tamanho"],
            "yolo_ms": yolo,
            "hsv_ms": hsv,
            "diferenca_ms": round(
                yolo - hsv,
                4,
            ),
            "reducao_percentual": round(
                (1 - hsv / yolo) * 100,
                4,
            ) if yolo else None,
        })

    return comparacoes


def resumir_fallback_hsv(resultados):
    grupos = {}

    for resultado in resultados:
        if resultado["tipo"] != "pipeline":
            continue
        if resultado["modelo"] == "":
            continue
        if resultado.get("erro"):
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

    for tamanho in ORDEM_PIPELINE:
        hsv_only = grupos.get((tamanho, "HSV-only"), 0)
        fallback = grupos.get((tamanho, "fallback"), 0)
        desconhecido = grupos.get((tamanho, "desconhecido"), 0)
        total = hsv_only + fallback + desconhecido

        resumo.append({
            "tamanho": tamanho,
            "hsv_only": hsv_only,
            "fallback_yolo": fallback,
            "desconhecido": desconhecido,
            "total_hsv_execucoes": total,
            "percentual_hsv_only": round(
                100.0 * hsv_only / total,
                2,
            ) if total else 0.0,
            "percentual_fallback": round(
                100.0 * fallback / total,
                2,
            ) if total else 0.0,
        })

    return resumo


def salvar_csv(caminho, linhas, campos):
    with caminho.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as arquivo:
        escritor = csv.DictWriter(
            arquivo,
            fieldnames=campos,
        )

        escritor.writeheader()
        escritor.writerows(linhas)


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark dos 20 modelos e do pipeline."
    )

    parser.add_argument(
        "--images",
        type=Path,
        nargs="+",
        default=IMAGENS_PADRAO,
        help=(
            "Lista de imagens usadas no benchmark. Cada imagem gera "
            "uma medição por configuração; com 10 imagens, cada "
            "modelo/pipeline terá 10 medições."
        ),
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=3,
        help="Número de execuções de warm-up.",
    )

    parser.add_argument(
        "--pipeline",
        action="store_true",
        help="Também mede o pipeline end-to-end.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR,
        help="Diretório dos resultados.",
    )

    args = parser.parse_args()

    if len(args.images) < 1:
        parser.error("--images deve conter ao menos uma imagem.")

    if args.warmup < 0:
        parser.error("--warmup deve ser >= 0.")

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "Preparando as entradas reais do pipeline "
        f"para {len(args.images)} imagem(ns)..."
    )

    lista_imagens = preparar_lista_imagens(args.images)

    print("Carregando os 20 modelos...")
    modelos = carregar_modelos()

    print("Executando warm-up...")

    fazer_warmup(
        modelos,
        lista_imagens,
        args.warmup,
    )

    print(
        "Medindo os 20 modelos "
        f"({len(lista_imagens)} imagem(ns) por configuração)..."
    )

    resultados = medir_modelos(
        modelos,
        lista_imagens,
    )

    if args.pipeline:
        print(
            "Medindo pipeline end-to-end "
            "(ordem balanceada YOLO/HSV e configurações embaralhadas)..."
        )

        resultados.extend(
            medir_pipeline(
                args.images,
                args.warmup,
                seed=SEED_BENCHMARK,
            )
        )

    resumo = resumir(resultados)

    comparacao = comparar_hsv_yolo(resumo)
    comparacao_pipeline = comparar_pipeline_hsv_yolo(resumo)
    fallback_hsv = resumir_fallback_hsv(resultados)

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
            "max_ms",
        ],
    )

    salvar_csv(
        args.output / "hsv_vs_yolo.csv",
        comparacao,
        [
            "tamanho",
            "yolo_ms",
            "hsv_ms",
            "diferenca_ms",
            "reducao_percentual",
        ],
    )

    salvar_csv(
        args.output / "pipeline_hsv_vs_yolo.csv",
        comparacao_pipeline,
        [
            "tamanho",
            "yolo_ms",
            "hsv_ms",
            "diferenca_ms",
            "reducao_percentual",
        ],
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

    dados = {
        "images": [str(caminho) for caminho in args.images],
        "n_images": len(args.images),
        "crop": "gerado pelo pipeline em memória",
        "models_dir": str(MODELS_DIR),
        "sizes": TAMANHOS,
        "model_files": NOMES_MODELOS,
        "measurements_per_configuration": len(args.images),
        "warmup": args.warmup,
        "interleaved": True,
        "order_balancing": True,
        "seed": SEED_BENCHMARK,
        "mode_order": "alternating_per_image",
        "pipeline_configuration_order": "shuffled_per_image",
        "model_count": 20,
        "pipeline_measured": args.pipeline,
        "pipeline_modes": ["yolo", "hsv"] if args.pipeline else [],
        "pipeline_configurations": {
            "homogeneous": list(ORDEM_TAMANHOS),
            "final": "M-N-M-M",
            "final_configuration": CONFIGURACAO_FINAL,
        },
        "results": resumo,
        "hsv_vs_yolo_stage": comparacao,
        "pipeline_hsv_vs_yolo": comparacao_pipeline,
        "hsv_fallback_summary": fallback_hsv,
    }

    (args.output / "summary.json").write_text(
        json.dumps(
            dados,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("Benchmark concluído.")
    print(f"Resultados: {args.output.resolve()}")

    limpar_cache()
    gc.collect()


if __name__ == "__main__":
    main()
