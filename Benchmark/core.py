"""
Camada pública e neutra para benchmarks de inferência.

Este módulo não conhece pipelines, famílias de modelos ou caminhos específicos.
O projeto consumidor fornece modelos, entradas e funções executáveis.
"""

import csv
import datetime
import json
import math
import os
import platform
import random
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence


class BenchmarkAdapter(Protocol):
    """Contrato opcional para conectar um projeto ao benchmark neutro."""

    def criar_modelos_individuais(
        self,
        imagens: Sequence[Path],
    ) -> Mapping[str, Callable[[], Any]]:
        ...

    def criar_variantes_sistema(
        self,
        imagens: Sequence[Path],
    ) -> Mapping[str, Callable[[], Any]]:
        ...


def sincronizar_dispositivo():
    """Sincroniza operações CUDA antes e depois da medição, quando disponível."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except (ImportError, RuntimeError):
        pass


def medir(executar: Callable[[], Any]) -> tuple[float, str]:
    """Mede uma execução em milissegundos e retorna tempo e erro."""
    sincronizar_dispositivo()
    inicio = time.perf_counter()
    erro = ""

    try:
        executar()
    except Exception as exc:
        erro = f"{type(exc).__name__}: {exc}"

    sincronizar_dispositivo()
    return (time.perf_counter() - inicio) * 1000.0, erro


def executar_warmup(
    executaveis: Sequence[tuple[str, Callable[[], Any]]],
    quantidade: int,
) -> None:
    """Executa sequências de aquecimento sem incluí-las nas medições."""
    for _ in range(quantidade):
        for _, executar in executaveis:
            medir(executar)


def medir_modelos_individuais(
    modelos: Mapping[str, Callable[[], Any]],
    repeticoes: int,
    warmup: int = 0,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """
    Mede modelos individuais por chave configurável.

    ``modelos`` deve associar identificadores arbitrários a funções sem argumentos.
    A entrada já deve estar preparada dentro de cada função.
    """
    itens = list(modelos.items())
    if not itens:
        return []

    executar_warmup(
        [(identificador, executar) for identificador, executar in itens],
        warmup,
    )

    rng = random.Random(seed)
    resultados = []

    for repeticao in range(1, repeticoes + 1):
        ordem = list(itens)
        rng.shuffle(ordem)

        for identificador, executar in ordem:
            tempo_ms, erro = medir(executar)
            resultados.append({
                "tipo": "modelo",
                "identificador": identificador,
                "rodada": repeticao,
                "tempo_ms": round(tempo_ms, 4),
                "erro": erro,
            })

    return resultados


def medir_variantes(
    variantes: Mapping[str, Callable[[], Any]],
    repeticoes: int,
    warmup: int = 0,
    seed: int = 42,
    alternar_ordem: bool = True,
) -> list[dict[str, Any]]:
    """
    Mede variantes de um pipeline ou sistema completo.

    As configurações são embaralhadas por repetição e, opcionalmente,
    a ordem das variantes é alternada para reduzir deriva temporal.
    """
    itens = list(variantes.items())
    executar_warmup(
        [(nome, executar) for nome, executar in itens],
        warmup,
    )

    rng = random.Random(seed)
    resultados = []

    for repeticao in range(1, repeticoes + 1):
        ordem_variantes = list(itens)
        rng.shuffle(ordem_variantes)

        if alternar_ordem and repeticao % 2 == 0:
            ordem_variantes.reverse()

        for posicao, (nome, executar) in enumerate(ordem_variantes, start=1):
            tempo_ms, erro = medir(executar)
            resultados.append({
                "tipo": "sistema",
                "identificador": nome,
                "rodada": repeticao,
                "ordem": posicao,
                "tempo_ms": round(tempo_ms, 4),
                "erro": erro,
            })

    return resultados


def _calcular_percentil(valores_ordenados: Sequence[float], percentil: float) -> float:
    """
    Calcula percentil por interpolação linear (equivalente ao método linear padrão)
    sobre uma sequência já ordenada de valores finitos.
    """
    if not valores_ordenados:
        return 0.0
    if len(valores_ordenados) == 1:
        return float(valores_ordenados[0])

    pos = (percentil / 100.0) * (len(valores_ordenados) - 1)
    idx_inf = math.floor(pos)
    idx_sup = math.ceil(pos)
    if idx_inf == idx_sup:
        return float(valores_ordenados[idx_inf])

    frac = pos - idx_inf
    return float(valores_ordenados[idx_inf]) * (1.0 - frac) + float(valores_ordenados[idx_sup]) * frac


def coletar_metadados_ambiente() -> dict[str, Any]:
    """
    Coleta metadados neutros do ambiente de execução (data, hora, CPU, GPU e runtime)
    sem dependência de domínio específico.
    """
    agora = datetime.datetime.now().astimezone()
    cpu_modelo = platform.processor() or platform.machine() or "desconhecido"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            for linha in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if linha.lower().startswith("model name"):
                    partes = linha.split(":", 1)
                    if len(partes) == 2 and partes[1].strip():
                        cpu_modelo = partes[1].strip()
                        break
        except OSError:
            pass

    gpu_disponivel = False
    gpu_nome = "CPU (sem GPU CUDA)"
    torch_versao: str | None = None
    try:
        import torch

        torch_versao = getattr(torch, "__version__", None)
        if torch.cuda.is_available():
            gpu_disponivel = True
            gpu_nome = str(torch.cuda.get_device_name(0))
    except (ImportError, RuntimeError):
        pass

    hardware_resumo = f"GPU: {gpu_nome}" if gpu_disponivel else f"CPU: {cpu_modelo}"
    return {
        "data_hora_iso": agora.isoformat(timespec="seconds"),
        "data": agora.strftime("%Y-%m-%d"),
        "hora": agora.strftime("%H:%M:%S"),
        "sistema_operacional": platform.platform(),
        "python_versao": platform.python_version(),
        "cpu_modelo": cpu_modelo,
        "cpu_nucleos_logicos": os.cpu_count(),
        "gpu_disponivel": gpu_disponivel,
        "gpu_nome": gpu_nome,
        "torch_versao": torch_versao,
        "hardware_resumo": hardware_resumo,
    }


def resumir(medicoes: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Calcula estatísticas descritivas, percentis (p50, p95, p99) e FPS por identificador."""
    grupos: dict[str, list[float]] = {}

    for medicao in medicoes:
        if medicao.get("erro"):
            continue

        identificador = medicao["identificador"]
        grupos.setdefault(str(identificador), []).append(
            float(medicao["tempo_ms"])
        )

    resumo = []
    for identificador, tempos in grupos.items():
        ordenados = sorted(tempos)
        media = statistics.mean(ordenados)
        fps = (1000.0 / media) if media > 0.0 else 0.0
        resumo.append({
            "identificador": identificador,
            "n": len(ordenados),
            "media_ms": round(media, 4),
            "desvio_padrao_ms": round(statistics.stdev(ordenados), 4)
            if len(ordenados) > 1 else 0.0,
            "min_ms": round(ordenados[0], 4),
            "p50_ms": round(_calcular_percentil(ordenados, 50.0), 4),
            "p95_ms": round(_calcular_percentil(ordenados, 95.0), 4),
            "p99_ms": round(_calcular_percentil(ordenados, 99.0), 4),
            "max_ms": round(ordenados[-1], 4),
            "fps": round(fps, 2),
        })

    return resumo


def salvar_csv(caminho: str | Path, linhas: Iterable[dict[str, Any]], campos: Sequence[str]) -> None:
    """Salva registros em CSV com campos definidos pelo chamador."""
    destino = Path(caminho)
    destino.parent.mkdir(parents=True, exist_ok=True)

    with destino.open("w", newline="", encoding="utf-8") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=list(campos), extrasaction="ignore")
        escritor.writeheader()
        escritor.writerows(linhas)


def salvar_json(caminho: str | Path, dados: dict[str, Any]) -> None:
    """Salva dados consolidados em JSON UTF-8."""
    destino = Path(caminho)
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(
        json.dumps(dados, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
