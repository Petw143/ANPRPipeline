"""
Script público neutro para medir modelos de IA e variantes de sistemas.

Este arquivo não contém nomes específicos de famílias de modelos, pipelines,
classes visuais ou caminhos fixos do projeto. Adaptadores específicos podem
fornecer os modelos e as funções executáveis para este benchmark.
"""

import importlib.util
import argparse
import time
from pathlib import Path

from ultralytics import YOLO

from core import (
    coletar_metadados_ambiente,
    medir_modelos_individuais,
    medir_variantes,
    resumir,
    salvar_csv,
    salvar_json,
)
from telemetria import (
    ColetorTelemetriaHardware,
    calcular_tamanho_em_disco_mb,
    medir_memoria_processo,
    resetar_pico_vram,
)


def analisar_especificacao(valor: str) -> tuple[str, Path]:
    if "=" not in valor:
        raise argparse.ArgumentTypeError(
            "Use o formato identificador=caminho-do-modelo"
        )

    identificador, caminho = valor.split("=", 1)
    identificador = identificador.strip()
    if not identificador or not caminho.strip():
        raise argparse.ArgumentTypeError(
            "O identificador e o caminho do modelo são obrigatórios"
        )

    return identificador, Path(caminho.strip()).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark neutro de modelos e variantes de sistemas"
    )
    parser.add_argument(
        "--model",
        action="append",
        type=analisar_especificacao,
        metavar="IDENTIFICADOR=CAMINHO",
        help="Modelo a medir; pode ser informado várias vezes.",
    )
    parser.add_argument("--images", nargs="+", type=Path, default=[])
    parser.add_argument(
        "--adapter",
        type=Path,
        help="Arquivo Python que implementa criar_modelos_individuais() e opcionalmente criar_variantes_sistema().",
    )
    parser.add_argument("--pipeline", action="store_true", help="Mede variantes completas quando o adaptador fornecê-las.")
    parser.add_argument("--task", default="detect", choices=("detect", "classify", "segment", "pose", "obb"))
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        default=None,
        help="Dispositivo de inferência no modo --model (ex.: cpu, 0, cuda:0).",
    )
    parser.add_argument(
        "--telemetria",
        default="off",
        choices=("off", "auto", "tegrastats", "vcgencmd", "thermal_sysfs"),
        help="Coleta opcional de telemetria térmica/energética em thread não-bloqueante.",
    )
    parser.add_argument(
        "--intervalo-telemetria",
        type=float,
        default=1.0,
        help="Intervalo de amostragem da telemetria em segundos.",
    )
    parser.add_argument("--output", type=Path, default=Path("benchmark_results"))
    args = parser.parse_args()
    inicio_benchmark = time.perf_counter()

    if args.repetitions < 1:
        parser.error("--repetitions deve ser >= 1")
    if args.warmup < 0:
        parser.error("--warmup deve ser >= 0")
    if args.intervalo_telemetria <= 0:
        parser.error("--intervalo-telemetria deve ser > 0")

    if not args.images:
        parser.error("Informe ao menos uma imagem com --images")

    imagens = [caminho.resolve() for caminho in args.images]
    for caminho in imagens:
        if not caminho.is_file():
            parser.error(f"Imagem não encontrada: {caminho}")

    medicoes = []
    tamanhos_modelos_mb: dict[str, float] = {}
    caminhos_modelos_unicos: list[Path] = []
    resetar_pico_vram()
    memoria_antes = medir_memoria_processo()
    coletor = ColetorTelemetriaHardware(
        backend=args.telemetria,
        intervalo_s=args.intervalo_telemetria,
    )
    coletor.iniciar()
    try:
        if args.adapter:
            adapter_path = args.adapter.resolve()
            if not adapter_path.is_file():
                parser.error(f"Adaptador não encontrado: {adapter_path}")

            spec = importlib.util.spec_from_file_location("benchmark_adapter", adapter_path)
            if spec is None or spec.loader is None:
                parser.error(f"Não foi possível carregar o adaptador: {adapter_path}")

            adaptador = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(adaptador)

            criar_modelos = getattr(adaptador, "criar_modelos_individuais", None)
            if not callable(criar_modelos):
                parser.error("O adaptador deve implementar criar_modelos_individuais(imagens)")

            executaveis_modelos = criar_modelos(imagens)
            medicoes.extend(medir_modelos_individuais(
                executaveis_modelos,
                repeticoes=args.repetitions,
                warmup=args.warmup,
                seed=args.seed,
            ))

            if args.pipeline:
                criar_variantes = getattr(adaptador, "criar_variantes_sistema", None)
                if not callable(criar_variantes):
                    parser.error("O adaptador não implementa criar_variantes_sistema(imagens)")

                medicoes.extend(medir_variantes(
                    criar_variantes(imagens),
                    repeticoes=args.repetitions,
                    warmup=args.warmup,
                    seed=args.seed,
                ))

            obter_caminhos = getattr(adaptador, "obter_caminhos_modelos", None)
            if callable(obter_caminhos):
                mapa_caminhos = obter_caminhos()
                if isinstance(mapa_caminhos, dict):
                    for ident, caminho_modelo in mapa_caminhos.items():
                        p = Path(caminho_modelo)
                        tamanhos_modelos_mb[str(ident)] = calcular_tamanho_em_disco_mb([p])
                        caminhos_modelos_unicos.append(p)

        else:
            if not args.model:
                parser.error("Informe --model ou --adapter")

            import cv2

            entradas = []
            for caminho in imagens:
                entrada = cv2.imread(str(caminho))
                if entrada is None:
                    raise FileNotFoundError(f"Não foi possível carregar a imagem: {caminho}")
                entradas.append(entrada)

            executaveis = {}
            for identificador, caminho in args.model:
                if not caminho.exists():
                    parser.error(f"Modelo não encontrado: {caminho}")

                tamanhos_modelos_mb[identificador] = calcular_tamanho_em_disco_mb([caminho])
                caminhos_modelos_unicos.append(caminho)
                modelo = YOLO(str(caminho), task=args.task)
                indice = [0]
                kwargs_exec = {"verbose": False, "save": False}
                if args.device is not None:
                    kwargs_exec["device"] = args.device

                def executar(modelo=modelo, indice=indice, kwargs_exec=kwargs_exec):
                    entrada = entradas[indice[0] % len(entradas)]
                    indice[0] += 1
                    return modelo(entrada, **kwargs_exec)

                executaveis[identificador] = executar

            medicoes.extend(medir_modelos_individuais(
                executaveis,
                repeticoes=args.repetitions,
                warmup=args.warmup,
                seed=args.seed,
            ))
    finally:
        telemetria_hardware = coletor.parar()
    memoria_depois = medir_memoria_processo()

    resumo = resumir(medicoes)
    duracao_execucao_s = round(time.perf_counter() - inicio_benchmark, 3)
    metadados_ambiente = coletar_metadados_ambiente()
    metadados_ambiente["duracao_execucao_s"] = duracao_execucao_s
    args.output.mkdir(parents=True, exist_ok=True)

    salvar_csv(
        args.output / "raw_measurements.csv",
        medicoes,
        ["tipo", "identificador", "rodada", "ordem", "tempo_ms", "erro"],
    )
    salvar_csv(
        args.output / "summary.csv",
        resumo,
        [
            "identificador",
            "n",
            "media_ms",
            "desvio_padrao_ms",
            "min_ms",
            "p50_ms",
            "p95_ms",
            "p99_ms",
            "max_ms",
            "fps",
        ],
    )

    salvar_json(
        args.output / "summary.json",
        {
            "metadata": metadados_ambiente,
            "images": [str(caminho) for caminho in imagens],
            "repetitions": args.repetitions,
            "warmup": args.warmup,
            "seed": args.seed,
            "task": args.task,
            "device": args.device,
            "tamanhos_modelos_mb": tamanhos_modelos_mb,
            "tamanho_total_modelos_mb": (
                calcular_tamanho_em_disco_mb(caminhos_modelos_unicos)
                if caminhos_modelos_unicos
                else 0.0
            ),
            "memoria": {
                "antes": memoria_antes,
                "depois": memoria_depois,
            },
            "telemetria_hardware": telemetria_hardware,
            "results": resumo,
        },
    )

    print(f"Benchmark concluído. Resultados: {args.output.resolve()}")


if __name__ == "__main__":
    main()
