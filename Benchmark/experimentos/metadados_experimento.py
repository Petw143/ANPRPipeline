"""
Utilitários padronizados de metadados científicos e exportação CSV/JSON
para os benchmarks isolados de ``Benchmark/experimentos/``.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

PROJETO_RAIZ = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = PROJETO_RAIZ / "Benchmark"
if str(BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_DIR))

from core import coletar_metadados_ambiente  # noqa: E402

COLUNAS_METADADOS_CSV = [
    "data_hora",
    "hardware_execucao",
    "gpu_nome",
    "duracao_benchmark_s",
]


def _obter_ultralytics_versao() -> str | None:
    try:
        import ultralytics

        return getattr(ultralytics, "__version__", None)
    except ImportError:
        return None


def _obter_git_commit() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(PROJETO_RAIZ),
            capture_output=True,
            text=True,
            check=False,
            timeout=3,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "desconhecido"


def montar_metadados_experimento(
    experimento_id: str,
    script_origem: str,
    objetivo: str,
    justificativa: str,
    metodologia: str,
    duracao_execucao_s: float,
    parametros: dict[str, Any] | None = None,
    origem_dados: dict[str, Any] | None = None,
    data_hora_sobrescrita: str | None = None,
) -> dict[str, Any]:
    """
    Constrói dicionário completo de metadados reprodutíveis combinando contexto
    científico (objetivo, justificativa, metodologia) e metadados do ambiente.
    """
    ambiente = coletar_metadados_ambiente()
    data_hora_iso = ambiente["data_hora_iso"]
    data = ambiente["data"]
    hora = ambiente["hora"]

    if data_hora_sobrescrita:
        texto = str(data_hora_sobrescrita).strip()
        data_hora_iso = texto
        partes = texto.replace("T", " ").split()
        if len(partes) >= 1:
            data = partes[0]
        if len(partes) >= 2:
            hora = partes[1]

    return {
        "experimento_id": experimento_id,
        "script_origem": script_origem,
        "objetivo": objetivo.strip(),
        "justificativa_cientifica": justificativa.strip(),
        "metodologia": metodologia.strip(),
        "execucao": {
            "data_hora": data_hora_iso,
            "data": data,
            "hora": hora,
            "duracao_execucao_s": round(float(duracao_execucao_s), 2),
        },
        "ambiente": {
            "sistema_operacional": ambiente["sistema_operacional"],
            "python_versao": ambiente["python_versao"],
            "torch_versao": ambiente["torch_versao"],
            "ultralytics_versao": _obter_ultralytics_versao(),
            "cpu_modelo": ambiente["cpu_modelo"],
            "cpu_nucleos_logicos": ambiente["cpu_nucleos_logicos"],
            "gpu_disponivel": ambiente["gpu_disponivel"],
            "gpu_nome": ambiente["gpu_nome"],
            "hardware_resumo": ambiente["hardware_resumo"],
            "git_commit": _obter_git_commit(),
        },
        "parametros": parametros or {},
        "origem_dados": origem_dados or {},
    }


def anexar_colunas_metadados_csv(
    registros: Iterable[dict[str, Any]],
    metadados: dict[str, Any],
) -> list[dict[str, Any]]:
    """Anexa colunas de procedência (`data_hora`, hardware, GPU e duração) a cada linha."""
    exec_info = metadados.get("execucao", {})
    amb_info = metadados.get("ambiente", {})
    extras = {
        "data_hora": exec_info.get("data_hora", ""),
        "hardware_execucao": amb_info.get("hardware_resumo", ""),
        "gpu_nome": amb_info.get("gpu_nome", ""),
        "duracao_benchmark_s": exec_info.get("duracao_execucao_s", ""),
    }
    saida = []
    for item in registros:
        linha = dict(item)
        linha.update(extras)
        saida.append(linha)
    return saida


def salvar_csv_experimento(
    registros: Iterable[dict[str, Any]],
    colunas: Sequence[str],
    caminho_csv: str | Path,
) -> Path:
    """Grava registros tabulares em CSV UTF-8 garantindo criação do diretório pai."""
    destino = Path(caminho_csv)
    destino.parent.mkdir(parents=True, exist_ok=True)
    colunas_lista = list(colunas)
    with destino.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=colunas_lista, extrasaction="ignore")
        writer.writeheader()
        for item in registros:
            writer.writerow({col: item.get(col, "") for col in colunas_lista})
    return destino


def salvar_metadados_json(metadados: dict[str, Any], caminho_json: str | Path) -> Path:
    """Salva o arquivo ``metadados.json`` formatado em UTF-8."""
    destino = Path(caminho_json)
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(metadados, indent=2, ensure_ascii=False), encoding="utf-8")
    return destino
