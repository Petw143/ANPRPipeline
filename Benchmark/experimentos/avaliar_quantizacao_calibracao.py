"""
Benchmark isolado de refinamento da quantização ONNX INT8 seletiva (CX-01).

Compara sistematicamente a linha de base ONNX FP32 e a quantização QDQ INT8 seletiva
original (``MinMax per-tensor`` do ``[C3-02b]``) contra combinações com ``per_channel=True``
e algoritmos baseados em histograma (``MinMax``, ``Entropy`` e ``Percentile``), usando
calibração em *streaming* (``CalibStridedMinMax=1``) para manter consumo constante de RAM.

Avalia duas dimensões complementares:
1. Desempenho end-to-end nas 172 imagens de ``Dataset/Test/`` (Total, Mercosul vs. Antigo,
   CER global, impacto de Regex, latência e tamanho em disco).
2. Fidelidade numérica *in-domain* contra o FP32 em amostras determinísticas de validação
   do Roboflow (``renavam`` e ``mercosur``), medindo concordância exata e CER vs. FP32.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Sequence

PROJETO_RAIZ = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = PROJETO_RAIZ / "Benchmark"
for caminho_sys in (PROJETO_RAIZ, BENCHMARK_DIR):
    if str(caminho_sys) not in sys.path:
        sys.path.insert(0, str(caminho_sys))

import cv2

import pipeline
from Benchmark.experimentos.avaliar_pareto import listar_imagens_avaliacao
from Benchmark.experimentos.comparar_yolo26_ocr import (
    _resumir_latencias,
    calcular_cer,
    extrair_placas_referencia,
    normalizar_texto_ocr,
)
from Benchmark.experimentos.metadados_experimento import (
    COLUNAS_METADADOS_CSV,
    anexar_colunas_metadados_csv,
    montar_metadados_experimento,
    salvar_csv_experimento,
    salvar_metadados_json,
)
from Benchmark.telemetria import (
    ColetorTelemetriaHardware,
    calcular_tamanho_em_disco_mb,
    medir_memoria_processo,
    resetar_pico_vram,
)
from Functions.cache_modelos import carregar_modelo_com_cache, limpar_cache
from main import (
    PlacaForaDoCarroException,
    carregar_rotulos,
    comparar_placa_com_rotulo,
)
from scripts.exportar_modelos import (
    TAMANHOS_MAPA,
    quantizar_onnx_int8_seletivo,
    resolver_tamanhos_por_familia,
)

EXPERIMENTO_ID = "cx_01_calibracao_int8"
OBJETIVO = (
    "Avaliar se a quantização ONNX INT8 seletiva com per_channel=True e algoritmos de "
    "calibração baseados em histograma (Entropy e Percentile) melhora a fidelidade numérica "
    "contra o FP32 no mercosur (Dataset/Test) e elimina a degradação in-domain no renavam."
)
JUSTIFICATIVA_CIENTIFICA = (
    "No [C3-02b], o INT8 seletivo com MinMax per-tensor reduziu o tamanho em 69,3% vs. ONNX "
    "FP32, mas perdeu fidelidade pontual no mercosur (87,3% -> 80,3%) e apresentou colapso "
    "in-domain no renavam (3/10). A quantização per-channel atribui uma escala INT8 por filtro "
    "convolucional, enquanto Entropy (KL) e Percentile mitigam outliers de ativação."
)
METODOLOGIA = (
    "Comparação controlada de 5 variantes M-N-M-M ONNX em CPU (modo_embarcado=True): "
    "fp32_referencia, int8_minmax_pertensor (300 imgs, [C3-02b]) e 3 variantes per_channel=True "
    "(minmax, entropy e percentile) sobre mercosur/renavam com CalibStridedMinMax=1 (streaming). "
    "Medição end-to-end nas 172 imagens e concordância in-domain (20 crops cada) contra FP32."
)

VARIANTES_PADRAO = [
    "fp32_referencia",
    "int8_minmax_pertensor",
    "int8_minmax_perchannel",
    "int8_entropy_perchannel",
    "int8_percentile_perchannel",
]

ESPECIFICACAO_VARIANTES: dict[str, dict[str, Any]] = {
    "fp32_referencia": {
        "descricao": "ONNX FP32 completo (linha de base sem quantização)",
        "tipo": "fp32",
        "per_channel": False,
        "metodo_calibracao": "nenhum",
    },
    "fp16": {
        "descricao": "ONNX FP16",
        "tipo": "fp16",
        "per_channel": False,
        "metodo_calibracao": "nenhum",
    },
    "int8_padrao": {
        "descricao": "ONNX INT8 padrão (sem proteção /model.23/)",
        "tipo": "int8_padrao",
        "per_channel": False,
        "metodo_calibracao": "minmax",
    },
    "int8_minmax_pertensor": {
        "descricao": "ONNX INT8 Seletivo (MinMax, per_channel=False, 300 imgs)",
        "tipo": "int8_existente",
        "per_channel": False,
        "metodo_calibracao": "minmax",
    },
    "int8_minmax_perchannel": {
        "descricao": "ONNX INT8 Seletivo (MinMax, per_channel=True, OCR recalibrado)",
        "tipo": "int8_cx01",
        "per_channel": True,
        "metodo_calibracao": "minmax",
        "subdir": "minmax_perchannel",
    },
    "int8_entropy_perchannel": {
        "descricao": "ONNX INT8 Seletivo (Entropy KL, per_channel=True, stride=1)",
        "tipo": "int8_cx01",
        "per_channel": True,
        "metodo_calibracao": "entropy",
        "subdir": "entropy_perchannel",
    },
    "int8_percentile_perchannel": {
        "descricao": "ONNX INT8 Seletivo (Percentile 99.999, per_channel=True, stride=1)",
        "tipo": "int8_cx01",
        "per_channel": True,
        "metodo_calibracao": "percentile",
        "subdir": "percentile_perchannel",
    },
}

COLUNAS_RESUMO_172 = [
    "variante",
    "descricao",
    "per_channel",
    "metodo_calibracao",
    "imagens_calibracao",
    "tempo_calibracao_s",
    "total_imagens",
    "det_ok",
    "det_pct",
    "ocr_bruto_ok",
    "ocr_bruto_pct",
    "ocr_ok",
    "ocr_pct",
    "passou_somente_por_regex",
    "validas_regex",
    "cer_medio_global",
    "mercosul_ok",
    "mercosul_total",
    "mercosul_pct",
    "antigo_ok",
    "antigo_total",
    "antigo_pct",
    "tempo_total_s",
    "latencia_media_ms",
    "latencia_p50_ms",
    "latencia_p95_ms",
    "fps",
    "tamanho_modelos_mb",
    "ram_rss_mb",
    "ram_pico_mb",
    "temp_media_c",
    "temp_max_c",
]
COLUNAS_RESUMO_172_CSV = COLUNAS_RESUMO_172 + COLUNAS_METADADOS_CSV

COLUNAS_FIDELIDADE_INDOMAIN = [
    "variante",
    "familia",
    "total_amostras",
    "leituras_validas_regex",
    "validas_regex_pct",
    "acordos_fp32",
    "acordo_fp32_pct",
    "cer_vs_fp32_medio",
    "media_chars_detectados",
    "confianca_media",
]
COLUNAS_FIDELIDADE_CSV = COLUNAS_FIDELIDADE_INDOMAIN + COLUNAS_METADADOS_CSV


def amostrar_imagens_deterministico(
    diretorio: str | Path,
    quantidade: int,
    seed: int = 42,
) -> list[Path]:
    """Seleciona de forma reprodutível ``quantidade`` imagens de um diretório."""
    pasta = Path(diretorio)
    if not pasta.is_dir():
        raise FileNotFoundError(f"Diretório de amostras não encontrado: {pasta}")

    exts = {".jpg", ".jpeg", ".png"}
    arquivos = sorted(
        (p for p in pasta.iterdir() if p.is_file() and p.suffix.lower() in exts),
        key=lambda p: p.name,
    )
    if not arquivos or quantidade <= 0:
        return []
    if quantidade >= len(arquivos):
        return arquivos
    rng = random.Random(seed)
    return sorted(rng.sample(arquivos, quantidade), key=lambda p: p.name)


def _pastas_por_preset(preset: str = "M-N-M-M") -> dict[str, str]:
    """Retorna o subdiretório (`V26Nano`, `V26Medium`, etc.) de cada família para o preset."""
    tamanhos = resolver_tamanhos_por_familia(preset=preset)
    return {familia: TAMANHOS_MAPA[letra] for familia, letra in tamanhos.items()}


def resolver_diretorios_padrao(
    preset: str = "M-N-M-M",
    fp32_root: str | Path | None = None,
    fp16_root: str | Path | None = None,
    int8_padrao_root: str | Path | None = None,
    seletivo_root: str | Path | None = None,
    cx01_root: str | Path | None = None,
    saida_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Resolve diretórios padrão por preset mantendo retrocompatibilidade com M-N-M-M."""
    preset_norm = str(preset).strip().upper()
    if preset_norm == "N-N-N-N":
        padroes = {
            "fp32_root": Path("Models/Exportados/nnnn/onnx_fp32"),
            "fp16_root": Path("Models/Exportados/nnnn/onnx_fp16"),
            "int8_padrao_root": Path("Models/Exportados/nnnn/onnx_int8_padrao"),
            "seletivo_root": Path("Models/Exportados/nnnn/onnx_int8_seletivo"),
            "cx01_root": Path("Models/Exportados/nnnn/cx_01_calibracao"),
            "saida_dir": Path("Benchmark/resultados_experimentos/cx_01_calibracao_int8_nnnn"),
        }
    else:
        padroes = {
            "fp32_root": Path("Models/Exportados/onnx_fp32"),
            "fp16_root": Path("Models/Exportados/onnx_fp16"),
            "int8_padrao_root": Path("Models/Exportados/onnx_int8"),
            "seletivo_root": Path("Models/Exportados/onnx_int8_seletivo"),
            "cx01_root": Path("Models/Exportados/cx_01"),
            "saida_dir": Path("Benchmark/resultados_experimentos/cx_01_calibracao_int8"),
        }

    overrides = {
        "fp32_root": fp32_root,
        "fp16_root": fp16_root,
        "int8_padrao_root": int8_padrao_root,
        "seletivo_root": seletivo_root,
        "cx01_root": cx01_root,
        "saida_dir": saida_dir,
    }
    return {
        chave: Path(overrides[chave]) if overrides[chave] is not None else padrao
        for chave, padrao in padroes.items()
    }


def resolver_caminhos_variante(
    variante: str,
    fp32_root: str | Path | None = None,
    seletivo_root: str | Path | None = None,
    cx01_root: str | Path | None = None,
    fp16_root: str | Path | None = None,
    int8_padrao_root: str | Path | None = None,
    preset: str = "M-N-M-M",
) -> dict[str, Path]:
    """Resolve os 4 caminhos ONNX (`detection`, `classification`, `mercosur`, `renavam`)."""
    if variante not in ESPECIFICACAO_VARIANTES:
        raise ValueError(f"Variante inválida '{variante}'.")

    dirs = resolver_diretorios_padrao(
        preset=preset,
        fp32_root=fp32_root,
        fp16_root=fp16_root,
        int8_padrao_root=int8_padrao_root,
        seletivo_root=seletivo_root,
        cx01_root=cx01_root,
    )
    pastas = _pastas_por_preset(preset)
    spec = ESPECIFICACAO_VARIANTES[variante]

    mapa_raiz = {
        "fp32": dirs["fp32_root"],
        "fp16": dirs["fp16_root"],
        "int8_padrao": dirs["int8_padrao_root"],
        "int8_existente": dirs["seletivo_root"],
    }
    if spec["tipo"] in mapa_raiz:
        raiz = mapa_raiz[spec["tipo"]]
    else:
        raiz = dirs["cx01_root"] / spec["subdir"]

    return {
        familia: raiz / pastas[familia] / f"{familia}.onnx"
        for familia in ("detection", "classification", "mercosur", "renavam")
    }


def preparar_modelos_variante(
    variante: str,
    fp32_root: str | Path | None = None,
    seletivo_root: str | Path | None = None,
    cx01_root: str | Path | None = None,
    fp16_root: str | Path | None = None,
    int8_padrao_root: str | Path | None = None,
    preset: str = "M-N-M-M",
    calibracao_dir: str | Path = "Dataset/Quantizacao/calibracao",
    max_imagens_calibracao: int = 50,
    regerar: bool = False,
) -> dict[str, Any]:
    """
    Garante os artefatos ONNX da variante. Para variantes ``cx_01``, reaproveita
    ``detection.onnx`` e ``classification.onnx`` de ``onnx_int8_seletivo`` (isolando
    o efeito de ``per_channel`` e calibração nas redes de OCR) e quantiza
    ``mercosur.onnx`` e ``renavam.onnx`` a partir do ONNX FP32 com ``stride=1``.
    """
    dirs = resolver_diretorios_padrao(
        preset=preset,
        fp32_root=fp32_root,
        fp16_root=fp16_root,
        int8_padrao_root=int8_padrao_root,
        seletivo_root=seletivo_root,
        cx01_root=cx01_root,
    )
    caminhos = resolver_caminhos_variante(
        variante,
        fp32_root=dirs["fp32_root"],
        seletivo_root=dirs["seletivo_root"],
        cx01_root=dirs["cx01_root"],
        fp16_root=dirs["fp16_root"],
        int8_padrao_root=dirs["int8_padrao_root"],
        preset=preset,
    )
    spec = ESPECIFICACAO_VARIANTES[variante]

    if spec["tipo"] in {"fp32", "fp16"}:
        return {"caminhos": caminhos, "imagens_calibracao": 0, "tempo_calibracao_s": 0.0}
    if spec["tipo"] in {"int8_existente", "int8_padrao"}:
        return {"caminhos": caminhos, "imagens_calibracao": 300, "tempo_calibracao_s": 0.0}

    meta_local = dirs["cx01_root"] / spec["subdir"] / "calibracao_info.json"
    todos_existem = all(p.is_file() for p in caminhos.values())
    if todos_existem and meta_local.is_file() and not regerar:
        info_salva = json.loads(meta_local.read_text(encoding="utf-8"))
        return {
            "caminhos": caminhos,
            "imagens_calibracao": int(info_salva.get("imagens_calibracao", max_imagens_calibracao)),
            "tempo_calibracao_s": float(info_salva.get("tempo_calibracao_s", 0.0)),
        }

    seletivo_base = resolver_caminhos_variante(
        "int8_minmax_pertensor",
        fp32_root=dirs["fp32_root"],
        seletivo_root=dirs["seletivo_root"],
        cx01_root=dirs["cx01_root"],
        fp16_root=dirs["fp16_root"],
        int8_padrao_root=dirs["int8_padrao_root"],
        preset=preset,
    )
    fp32_base = resolver_caminhos_variante(
        "fp32_referencia",
        fp32_root=dirs["fp32_root"],
        seletivo_root=dirs["seletivo_root"],
        cx01_root=dirs["cx01_root"],
        fp16_root=dirs["fp16_root"],
        int8_padrao_root=dirs["int8_padrao_root"],
        preset=preset,
    )

    for fam in ("detection", "classification"):
        caminhos[fam].parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(seletivo_base[fam], caminhos[fam])

    caminhos["mercosur"].parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    detalhes: dict[str, Any] = {}
    for fam in ("mercosur", "renavam"):
        yaml_cal = Path(calibracao_dir) / f"calibracao_{fam}.yaml"
        detalhes[fam] = quantizar_onnx_int8_seletivo(
            caminho_onnx_fp32=fp32_base[fam],
            caminho_saida_int8=caminhos[fam],
            caminho_yaml_calibracao=yaml_cal,
            imgsz=640,
            excluir_cabeca_detect=True,
            per_channel=bool(spec["per_channel"]),
            metodo_calibracao=str(spec["metodo_calibracao"]),
            max_imagens_calibracao=max_imagens_calibracao,
        )
    tempo_cal = round(time.perf_counter() - t0, 2)

    payload_local = {
        "preset": preset,
        "variante": variante,
        "per_channel": bool(spec["per_channel"]),
        "metodo_calibracao": spec["metodo_calibracao"],
        "imagens_calibracao": max_imagens_calibracao,
        "tempo_calibracao_s": tempo_cal,
        "detalhes": detalhes,
    }
    meta_local.write_text(json.dumps(payload_local, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "caminhos": caminhos,
        "imagens_calibracao": max_imagens_calibracao,
        "tempo_calibracao_s": tempo_cal,
    }


def resumir_fidelidade_indomain(
    variante: str,
    familia: str,
    leituras_variante: Sequence[dict[str, Any]],
    leituras_fp32: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """
    Calcula concordância exata e CER médio das leituras de uma variante INT8
    contra as leituras da referência FP32 sobre as mesmas amostras *in-domain*.
    """
    total = len(leituras_fp32)
    acordos = 0
    validas = 0
    cers: list[float] = []
    comprimentos: list[int] = []
    confs: list[float] = []

    for pred, ref in zip(leituras_variante, leituras_fp32):
        placa_pred = normalizar_texto_ocr(pred.get("placa", ""))
        placa_ref = normalizar_texto_ocr(ref.get("placa", ""))
        if pred.get("valida"):
            validas += 1
        if placa_pred == placa_ref:
            acordos += 1
        cers.append(calcular_cer(placa_pred, placa_ref) if placa_ref else (0.0 if not placa_pred else 1.0))
        comprimentos.append(len(normalizar_texto_ocr(pred.get("placa_bruta", ""))))
        confs.append(float(pred.get("confianca", 0.0)))

    return {
        "variante": variante,
        "familia": familia,
        "total_amostras": total,
        "leituras_validas_regex": validas,
        "validas_regex_pct": round((validas / total) * 100.0, 2) if total else 0.0,
        "acordos_fp32": acordos,
        "acordo_fp32_pct": round((acordos / total) * 100.0, 2) if total else 0.0,
        "cer_vs_fp32_medio": round(statistics.mean(cers), 4) if cers else 0.0,
        "media_chars_detectados": round(statistics.mean(comprimentos), 2) if comprimentos else 0.0,
        "confianca_media": round(statistics.mean(confs), 4) if confs else 0.0,
    }


def _avaliar_indomain_familia(
    familia: str,
    modelo_path: Path,
    amostras: list[Path],
    device: str = "cpu",
) -> list[dict[str, Any]]:
    """Executa leitura direta do modelo OCR (`mercosur` ou `renavam`) em crops in-domain."""
    limpar_cache()
    modelo = carregar_modelo_com_cache(str(modelo_path), task="detect")
    tipo_placa = "antigo" if familia == "renavam" else "mercosul"
    resultados: list[dict[str, Any]] = []

    for img_path in amostras:
        img = cv2.imread(str(img_path))
        if img is None:
            resultados.append({"placa": "", "placa_bruta": "", "valida": False, "confianca": 0.0})
            continue
        placa_final, valida, conf_media, placa_bruta = pipeline.detectar_e_ler_caracteres(
            img,
            tipo_placa,
            modelo if familia == "mercosur" else None,
            modelo if familia == "renavam" else None,
            salvar_resultados=False,
            device=device,
        )
        resultados.append(
            {
                "imagem": img_path.name,
                "placa": placa_final,
                "placa_bruta": placa_bruta,
                "valida": bool(valida),
                "confianca": float(conf_media),
            }
        )
    return resultados


def avaliar_variante_172(
    variante: str,
    caminhos: dict[str, Path],
    imagens: list[Path],
    rotulos: dict[str, Any],
    imagens_calibracao: int,
    tempo_calibracao_s: float,
    device: str = "cpu",
    telemetria_backend: str = "off",
) -> dict[str, Any]:
    """Executa o pipeline completo nas 172 imagens usando os modelos ONNX da variante."""
    spec = ESPECIFICACAO_VARIANTES[variante]
    tamanho_mb = calcular_tamanho_em_disco_mb(caminhos.values())

    limpar_cache()
    gc.collect()

    if imagens:
        try:
            pipeline.processar_placa(
                str(imagens[0]),
                modelo_deteccao_path=str(caminhos["detection"]),
                modelo_classificacao_path=str(caminhos["classification"]),
                modelo_piv_path=str(caminhos["mercosur"]),
                modelo_renavam_path=str(caminhos["renavam"]),
                usar_classificacao_cor=False,
                modo_embarcado=True,
                device=device,
            )
        except Exception:
            pass

    resetar_pico_vram()
    coletor = ColetorTelemetriaHardware(backend=telemetria_backend, intervalo_s=1.0)
    coletor.iniciar()

    det_ok = 0
    ocr_bruto_ok = 0
    ocr_ok = 0
    passou_regex = 0
    validas_regex = 0
    mercosul_ok = 0
    antigo_ok = 0
    cers: list[float] = []
    tempos_ms: list[float] = []

    total_mercosul = sum(
        1 for p in imagens
        if isinstance(rotulos.get(p.name), dict) and rotulos[p.name].get("modelo") == "mercosul"
    )
    total_antigo = sum(
        1 for p in imagens
        if isinstance(rotulos.get(p.name), dict) and rotulos[p.name].get("modelo") == "antigo"
    )

    t_inicio = time.perf_counter()
    try:
        for p in imagens:
            rotulo = rotulos.get(p.name) or {}
            placas_ref = extrair_placas_referencia(rotulo)
            modelo_bruto = rotulo.get("modelo")
            modelo_esperado = modelo_bruto.strip().lower() if isinstance(modelo_bruto, str) else ""
            t0 = time.perf_counter()
            try:
                res = pipeline.processar_placa(
                    str(p),
                    modelo_deteccao_path=str(caminhos["detection"]),
                    modelo_classificacao_path=str(caminhos["classification"]),
                    modelo_piv_path=str(caminhos["mercosur"]),
                    modelo_renavam_path=str(caminhos["renavam"]),
                    usar_classificacao_cor=False,
                    modo_embarcado=True,
                    device=device,
                )
                tempos_ms.append((time.perf_counter() - t0) * 1000.0)
                det_ok += 1

                placa_bruta = normalizar_texto_ocr(res.get("placa_bruta", ""))
                placa_final = normalizar_texto_ocr(res.get("placa", ""))
                if res.get("valida"):
                    validas_regex += 1

                ac_bruto = comparar_placa_com_rotulo(placa_bruta, rotulo)
                ac_final = comparar_placa_com_rotulo(placa_final, rotulo)
                if ac_bruto:
                    ocr_bruto_ok += 1
                if ac_final:
                    ocr_ok += 1
                    if modelo_esperado == "mercosul":
                        mercosul_ok += 1
                    elif modelo_esperado == "antigo":
                        antigo_ok += 1
                if (not ac_bruto) and ac_final:
                    passou_regex += 1

                if placas_ref:
                    cers.append(calcular_cer(placa_final, rotulo))
            except (ValueError, PlacaForaDoCarroException, Exception):
                tempos_ms.append((time.perf_counter() - t0) * 1000.0)
                if placas_ref:
                    cers.append(1.0)
    finally:
        telemetria_resumo = coletor.parar()

    tempo_total_s = time.perf_counter() - t_inicio
    mem_depois = medir_memoria_processo()
    stats = _resumir_latencias(tempos_ms)
    total = len(imagens)

    return {
        "variante": variante,
        "descricao": spec["descricao"],
        "per_channel": bool(spec["per_channel"]),
        "metodo_calibracao": spec["metodo_calibracao"],
        "imagens_calibracao": imagens_calibracao,
        "tempo_calibracao_s": tempo_calibracao_s,
        "total_imagens": total,
        "det_ok": det_ok,
        "det_pct": round((det_ok / total) * 100.0, 2) if total else 0.0,
        "ocr_bruto_ok": ocr_bruto_ok,
        "ocr_bruto_pct": round((ocr_bruto_ok / total) * 100.0, 2) if total else 0.0,
        "ocr_ok": ocr_ok,
        "ocr_pct": round((ocr_ok / total) * 100.0, 2) if total else 0.0,
        "passou_somente_por_regex": passou_regex,
        "validas_regex": validas_regex,
        "cer_medio_global": round(statistics.mean(cers), 4) if cers else 0.0,
        "mercosul_ok": mercosul_ok,
        "mercosul_total": total_mercosul,
        "mercosul_pct": round((mercosul_ok / total_mercosul) * 100.0, 2) if total_mercosul else 0.0,
        "antigo_ok": antigo_ok,
        "antigo_total": total_antigo,
        "antigo_pct": round((antigo_ok / total_antigo) * 100.0, 2) if total_antigo else 0.0,
        "tempo_total_s": round(tempo_total_s, 2),
        "latencia_media_ms": stats["media"],
        "latencia_p50_ms": stats["p50"],
        "latencia_p95_ms": stats["p95"],
        "fps": stats["fps"],
        "tamanho_modelos_mb": tamanho_mb,
        "ram_rss_mb": mem_depois.get("ram_rss_mb"),
        "ram_pico_mb": mem_depois.get("ram_pico_mb"),
        "temp_media_c": telemetria_resumo.get("temp_media_c"),
        "temp_max_c": telemetria_resumo.get("temp_max_c"),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark comparativo CX-01: per_channel e calibração Entropy/Percentile no ONNX INT8"
    )
    parser.add_argument("--preset", choices=("M-N-M-M", "N-N-N-N"), default="M-N-M-M")
    parser.add_argument("--variantes", nargs="+", default=VARIANTES_PADRAO, choices=list(ESPECIFICACAO_VARIANTES))
    parser.add_argument("--fp32-root", type=Path, default=None)
    parser.add_argument("--fp16-root", type=Path, default=None)
    parser.add_argument("--int8-padrao-root", type=Path, default=None)
    parser.add_argument("--seletivo-root", type=Path, default=None)
    parser.add_argument("--cx01-root", type=Path, default=None)
    parser.add_argument("--max-imagens-calibracao", type=int, default=50)
    parser.add_argument("--amostras-indomain", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--regerar", action="store_true")
    parser.add_argument("--apenas-calibrar", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dataset-dir", type=Path, default=Path("Dataset/Test"))
    parser.add_argument("--rotulos", type=Path, default=Path("Dataset/dataset_rotulos.json"))
    parser.add_argument(
        "--saida-dir",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--telemetria",
        default="auto",
        choices=("auto", "off", "tegrastats", "vcgencmd", "thermal_sysfs"),
    )
    parser.add_argument("--limite", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    dirs = resolver_diretorios_padrao(
        preset=args.preset,
        fp32_root=args.fp32_root,
        fp16_root=args.fp16_root,
        int8_padrao_root=args.int8_padrao_root,
        seletivo_root=args.seletivo_root,
        cx01_root=args.cx01_root,
        saida_dir=args.saida_dir,
    )
    saida_dir = dirs["saida_dir"]

    imagens = listar_imagens_avaliacao(args.dataset_dir, limite=args.limite)
    if args.dry_run:
        print(
            f"[DRY-RUN] {EXPERIMENTO_ID} (preset={args.preset}): {len(args.variantes)} variantes × {len(imagens)} imgs "
            f"+ {args.amostras_indomain} amostras in-domain -> {saida_dir}"
        )
        for v in args.variantes:
            print(f"  - {v}: {ESPECIFICACAO_VARIANTES[v]['descricao']}")
        return

    inicio_exp = time.perf_counter()
    preparados: dict[str, dict[str, Any]] = {}
    for variante in args.variantes:
        print(f"\n[PREP] Preparando modelos de '{variante}' (preset={args.preset})...")
        preparados[variante] = preparar_modelos_variante(
            variante,
            fp32_root=dirs["fp32_root"],
            seletivo_root=dirs["seletivo_root"],
            cx01_root=dirs["cx01_root"],
            fp16_root=dirs["fp16_root"],
            int8_padrao_root=dirs["int8_padrao_root"],
            preset=args.preset,
            max_imagens_calibracao=args.max_imagens_calibracao,
            regerar=args.regerar,
        )
        print(
            f"  -> OK (calibracao={preparados[variante]['imagens_calibracao']} imgs | "
            f"tempo={preparados[variante]['tempo_calibracao_s']} s)"
        )

    if args.apenas_calibrar:
        print(f"\nCalibração concluída em {time.perf_counter() - inicio_exp:.2f} s.")
        return

    rotulos = carregar_rotulos(str(args.rotulos))
    amostras_por_familia: dict[str, list[Path]] = {}
    for fam in ("renavam", "mercosur"):
        dir_val = Path(f"Dataset/Quantizacao/raw/{fam}/valid/images")
        if dir_val.is_dir():
            amostras_por_familia[fam] = amostrar_imagens_deterministico(
                dir_val,
                quantidade=args.amostras_indomain,
                seed=args.seed,
            )

    # Garante referência FP32 para comparação in-domain mesmo quando filtrada
    if "fp32_referencia" not in preparados:
        preparados["fp32_referencia"] = preparar_modelos_variante(
            "fp32_referencia",
            fp32_root=dirs["fp32_root"],
            seletivo_root=dirs["seletivo_root"],
            cx01_root=dirs["cx01_root"],
            fp16_root=dirs["fp16_root"],
            int8_padrao_root=dirs["int8_padrao_root"],
            preset=args.preset,
        )

    referencias_fp32: dict[str, list[dict[str, Any]]] = {}
    for fam, amostras in amostras_por_familia.items():
        referencias_fp32[fam] = _avaliar_indomain_familia(
            fam,
            preparados["fp32_referencia"]["caminhos"][fam],
            amostras,
            device=args.device,
        )

    resumos_172: list[dict[str, Any]] = []
    fidelidade_rows: list[dict[str, Any]] = []

    for idx, variante in enumerate(args.variantes, start=1):
        prep = preparados[variante]
        print(f"\n[{idx}/{len(args.variantes)}] Avaliando {variante} ({len(imagens)} imgs + in-domain)...")
        resumo = avaliar_variante_172(
            variante=variante,
            caminhos=prep["caminhos"],
            imagens=imagens,
            rotulos=rotulos,
            imagens_calibracao=prep["imagens_calibracao"],
            tempo_calibracao_s=prep["tempo_calibracao_s"],
            device=args.device,
            telemetria_backend=args.telemetria,
        )
        resumos_172.append(resumo)
        print(
            f"  -> 172 imgs: {resumo['ocr_ok']}/{resumo['total_imagens']} ({resumo['ocr_pct']:.2f}%) | "
            f"Mercosul {resumo['mercosul_ok']}/{resumo['mercosul_total']} ({resumo['mercosul_pct']:.2f}%) | "
            f"Antigo {resumo['antigo_ok']}/{resumo['antigo_total']} ({resumo['antigo_pct']:.2f}%) | "
            f"CER={resumo['cer_medio_global']:.4f} | {resumo['latencia_media_ms']:.1f} ms"
        )

        for fam, amostras in amostras_por_familia.items():
            leituras = (
                referencias_fp32[fam]
                if variante == "fp32_referencia"
                else _avaliar_indomain_familia(fam, prep["caminhos"][fam], amostras, device=args.device)
            )
            fid = resumir_fidelidade_indomain(variante, fam, leituras, referencias_fp32[fam])
            fidelidade_rows.append(fid)
            print(
                f"  -> In-domain ({fam}, n={fid['total_amostras']}): "
                f"AcordoFP32={fid['acordos_fp32']}/{fid['total_amostras']} ({fid['acordo_fp32_pct']:.1f}%) | "
                f"Regex={fid['leituras_validas_regex']}/{fid['total_amostras']} | "
                f"CER_vs_FP32={fid['cer_vs_fp32_medio']:.4f}"
            )

    duracao_s = time.perf_counter() - inicio_exp
    metadados = montar_metadados_experimento(
        experimento_id=EXPERIMENTO_ID,
        script_origem="Benchmark/experimentos/avaliar_quantizacao_calibracao.py",
        objetivo=OBJETIVO,
        justificativa=JUSTIFICATIVA_CIENTIFICA,
        metodologia=METODOLOGIA,
        duracao_execucao_s=duracao_s,
        parametros={
            "preset": args.preset,
            "variantes": args.variantes,
            "max_imagens_calibracao_cx01": args.max_imagens_calibracao,
            "amostras_indomain": args.amostras_indomain,
            "seed": args.seed,
            "device": args.device,
            "telemetria": args.telemetria,
            "streaming_calibracao": "CalibStridedMinMax=1",
            "total_imagens_172": len(imagens),
        },
        origem_dados={
            "dataset_dir": str(args.dataset_dir),
            "rotulos_json": str(args.rotulos),
            "calibracao_dir": "Dataset/Quantizacao/calibracao",
            "indomain_renavam": "Dataset/Quantizacao/raw/renavam/valid/images",
            "indomain_mercosur": "Dataset/Quantizacao/raw/mercosur/valid/images",
        },
    )
    metadados["resumo_172"] = resumos_172
    metadados["fidelidade_indomain"] = fidelidade_rows

    saida_dir.mkdir(parents=True, exist_ok=True)
    salvar_csv_experimento(
        anexar_colunas_metadados_csv(resumos_172, metadados),
        COLUNAS_RESUMO_172_CSV,
        saida_dir / "calibracao_resumo_172.csv",
    )
    salvar_csv_experimento(
        anexar_colunas_metadados_csv(fidelidade_rows, metadados),
        COLUNAS_FIDELIDADE_CSV,
        saida_dir / "fidelidade_indomain.csv",
    )
    salvar_metadados_json(metadados, saida_dir / "metadados.json")

    print(f"\nExperimento {EXPERIMENTO_ID} concluído em {duracao_s:.2f} s -> {saida_dir}")


if __name__ == "__main__":
    main()
