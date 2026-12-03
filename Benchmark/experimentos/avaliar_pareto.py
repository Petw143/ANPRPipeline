"""
Benchmark isolado da Fronteira de Pareto para configurações do ANPRPipeline (C4-02).
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

PROJETO_RAIZ = Path(__file__).resolve().parents[2]
if str(PROJETO_RAIZ) not in sys.path:
    sys.path.insert(0, str(PROJETO_RAIZ))

import numpy as np

import pipeline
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
from Functions.cache_modelos import limpar_cache
from Functions.validar_placa_mercosul import corrigir_placa, validar_placa
from main import (
    carregar_rotulos,
    comparar_modelo_com_rotulo,
    comparar_placa_com_rotulo,
)

EXPERIMENTO_ID = "c4_02_pareto"
OBJETIVO = (
    "Mapear empiricamente a Fronteira de Pareto (Acurácia end-to-end vs. Latência/Tamanho) "
    "cruzando combinações arquiteturais (M-N-M-M, S-N-S-S, N-N-S-S, N-N-N-N), modos de "
    "classificação (YOLO vs. HSV + fallback) e resoluções de OCR (640, 416, 320)."
)
JUSTIFICATIVA_CIENTIFICA = (
    "Modelos maiores (Medium) nem sempre maximizam o custo-benefício em hardware embarcado "
    "(Jetson Orin Nano / Raspberry Pi 5). Medir toda a grade fatorial nas 172 imagens "
    "identifica pontos não-dominados e quantifica o impacto real do classificador HSV e "
    "da correção posicional Regex conforme a capacidade da rede diminui."
)
METODOLOGIA = (
    "Avaliação fatorial completa 4×2×3 (24 configurações) nas 172 imagens de Dataset/Test/ "
    "com modo_embarcado=True, warmup prévio em imagens[0] antes da cronometragem, limpeza de "
    "cache entre presets e análise por classe (Mercosul vs. Antigo) + resgate por Regex."
)

MAPA_TAMANHOS = {
    "N": "V26Nano",
    "S": "V26Small",
    "M": "V26Medium",
    "L": "V26Large",
    "X": "V26ExtraLarge",
}

PRESETS_PADRAO = ["M-N-M-M", "S-N-S-S", "N-N-S-S", "N-N-N-N"]
MODOS_PADRAO = ["yolo", "hsv"]
IMGSZ_OCR_PADRAO = [640, 416, 320]

ARQUIVOS_FAMILIA = {
    "detection": "detection.pt",
    "classification": "classification.pt",
    "mercosur": "mercosur.pt",
    "renavam": "renavam.pt",
}

COLUNAS_RESULTADOS = [
    "preset",
    "modo_classificacao",
    "imgsz_deteccao",
    "imgsz_classificacao",
    "imgsz_ocr",
    "formato",
    "device",
    "total_imagens",
    "det_ok",
    "det_pct",
    "erros_det",
    "fora_carro",
    "erros_gerais",
    "cls_ok",
    "cls_total",
    "cls_pct",
    "hsv_aceitos_direto",
    "hsv_fallback_yolo",
    "hsv_direto_pct",
    "validas_regex",
    "regex_pct",
    "passou_somente_por_regex",
    "ocr_ok",
    "ocr_pct",
    "mercosul_ok",
    "mercosul_pct",
    "antigo_ok",
    "antigo_pct",
    "tempo_total_s",
    "latencia_media_ms",
    "latencia_std_ms",
    "latencia_p50_ms",
    "latencia_p95_ms",
    "fps",
    "tamanho_modelos_mb",
    "ram_rss_mb",
    "na_fronteira_pareto",
]
COLUNAS_CSV = COLUNAS_RESULTADOS + COLUNAS_METADADOS_CSV


def resolver_caminhos_preset(
    preset: str,
    models_root: str | Path = "Models/V26",
    formato: str = "pt",
) -> dict[str, str]:
    """Resolve os 4 caminhos de modelo a partir de um preset (`DET-CLS-MERC-REN`)."""
    partes = [p.strip().upper() for p in str(preset).split("-") if p.strip()]
    if len(partes) != 4:
        raise ValueError(
            f"Preset inválido '{preset}'. Use 4 siglas separadas por '-' (ex.: M-N-M-M)."
        )

    familias = ("detection", "classification", "mercosur", "renavam")
    raiz = Path(models_root)
    caminhos: dict[str, str] = {}
    for familia, sigla in zip(familias, partes):
        if sigla not in MAPA_TAMANHOS:
            raise ValueError(
                f"Sigla de tamanho inválida '{sigla}' no preset '{preset}'. "
                f"Válidas: {', '.join(MAPA_TAMANHOS)}."
            )
        base_pt = raiz / MAPA_TAMANHOS[sigla] / ARQUIVOS_FAMILIA[familia]
        caminhos[familia] = pipeline.resolver_caminho_modelo_formato(str(base_pt), formato)
    return caminhos


def calcular_tamanho_preset_mb(caminhos: dict[str, str]) -> float:
    """Soma o tamanho em MiB dos arquivos ou diretórios de modelos do preset."""
    return calcular_tamanho_em_disco_mb(caminhos.values())


def medir_ram_rss_mb() -> float:
    """Mede RSS atual do processo em MiB via utilitário neutro de telemetria."""
    return float(medir_memoria_processo()["ram_rss_mb"] or 0.0)


def gerar_grade_experimentos(
    presets: list[str] | tuple[str, ...],
    modos: list[str] | tuple[str, ...],
    imgsz_ocr_lista: list[int] | tuple[int, ...],
    imgsz_deteccao: int = 640,
    imgsz_classificacao: int = 320,
) -> list[dict[str, Any]]:
    """Gera a matriz ordenada de configurações agrupada por preset."""
    grade: list[dict[str, Any]] = []
    for preset in presets:
        for modo in modos:
            modo_norm = str(modo).strip().lower()
            if modo_norm not in {"yolo", "hsv"}:
                raise ValueError(f"Modo de classificação inválido '{modo}'. Use 'yolo' ou 'hsv'.")
            for imgsz_ocr in imgsz_ocr_lista:
                grade.append(
                    {
                        "preset": str(preset).strip().upper(),
                        "modo_classificacao": modo_norm,
                        "imgsz_deteccao": int(imgsz_deteccao),
                        "imgsz_classificacao": int(imgsz_classificacao),
                        "imgsz_ocr": int(imgsz_ocr),
                    }
                )
    return grade


def calcular_fronteira_pareto(
    registros: list[dict[str, Any]],
    chave_acuracia: str = "ocr_pct",
    chave_latencia: str = "latencia_media_ms",
) -> list[dict[str, Any]]:
    """
    Identifica pontos não-dominados na Fronteira de Pareto
    (maximiza `chave_acuracia` e minimiza `chave_latencia`).
    """
    atualizados: list[dict[str, Any]] = []
    for idx, ponto in enumerate(registros):
        acc_a = float(ponto[chave_acuracia])
        lat_a = float(ponto[chave_latencia])
        dominado = False
        for jdx, outro in enumerate(registros):
            if idx == jdx:
                continue
            acc_b = float(outro[chave_acuracia])
            lat_b = float(outro[chave_latencia])
            if acc_b >= acc_a and lat_b <= lat_a and (acc_b > acc_a or lat_b < lat_a):
                dominado = True
                break
        copia = dict(ponto)
        copia["na_fronteira_pareto"] = not dominado
        atualizados.append(copia)
    return atualizados


def listar_imagens_avaliacao(diretorio: str | Path, limite: int | None = None) -> list[Path]:
    """Lista imagens `.jpg`/`.jpeg`/`.png` ordenadas numericamente pelo nome."""
    pasta = Path(diretorio)
    if not pasta.is_dir():
        raise FileNotFoundError(f"Diretório de imagens não encontrado: {pasta}")

    exts = {".jpg", ".jpeg", ".png"}
    arquivos = sorted(
        [p for p in pasta.iterdir() if p.is_file() and p.suffix.lower() in exts],
        key=lambda p: (0, int(p.stem)) if p.stem.isdigit() else (1, p.name),
    )
    if limite is not None:
        arquivos = arquivos[:limite]
    return arquivos


def avaliar_configuracao(
    config: dict[str, Any],
    imagens: list[Path],
    rotulos: dict[str, Any],
    models_root: str | Path = "Models/V26",
    formato: str = "pt",
    device: str = "cpu",
    limiar_confianca_cor: float = 0.85,
) -> dict[str, Any]:
    """Executa uma configuração completa sobre todas as imagens e calcula métricas."""
    caminhos = resolver_caminhos_preset(
        config["preset"],
        models_root=models_root,
        formato=formato,
    )
    usar_hsv = config["modo_classificacao"] == "hsv"

    if imagens:
        try:
            pipeline.processar_placa(
                str(imagens[0]),
                modelo_deteccao_path=caminhos["detection"],
                modelo_classificacao_path=caminhos["classification"],
                modelo_piv_path=caminhos["mercosur"],
                modelo_renavam_path=caminhos["renavam"],
                usar_classificacao_cor=usar_hsv,
                limiar_confianca_cor=limiar_confianca_cor,
                modo_embarcado=True,
                device=device,
                imgsz_deteccao=config["imgsz_deteccao"],
                imgsz_classificacao=config["imgsz_classificacao"],
                imgsz_ocr=config["imgsz_ocr"],
            )
        except Exception:
            pass

    det_ok = 0
    erros_det = 0
    fora_carro = 0
    erros_gerais = 0
    cls_ok = 0
    cls_total = 0
    hsv_aceitos_direto = 0
    hsv_fallback_yolo = 0
    validas_regex = 0
    passou_somente_por_regex = 0
    ocr_ok = 0
    mercosul_ok = 0
    antigo_ok = 0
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
    for p in imagens:
        rotulo = rotulos.get(p.name)
        modelo_esperado = rotulo.get("modelo") if isinstance(rotulo, dict) else None
        t0 = time.perf_counter()
        try:
            res = pipeline.processar_placa(
                str(p),
                modelo_deteccao_path=caminhos["detection"],
                modelo_classificacao_path=caminhos["classification"],
                modelo_piv_path=caminhos["mercosur"],
                modelo_renavam_path=caminhos["renavam"],
                usar_classificacao_cor=usar_hsv,
                limiar_confianca_cor=limiar_confianca_cor,
                modo_embarcado=True,
                device=device,
                imgsz_deteccao=config["imgsz_deteccao"],
                imgsz_classificacao=config["imgsz_classificacao"],
                imgsz_ocr=config["imgsz_ocr"],
            )
            tempos_ms.append((time.perf_counter() - t0) * 1000.0)
            det_ok += 1

            metodo_cls = str(res.get("metodo_classificacao", "")).strip().lower()
            if usar_hsv:
                if metodo_cls == "cor":
                    hsv_aceitos_direto += 1
                else:
                    hsv_fallback_yolo += 1

            tipo_det = str(res.get("tipo", "")).strip().lower() or None
            cls_cmp = comparar_modelo_com_rotulo(tipo_det, rotulo)
            if cls_cmp is not None:
                cls_total += 1
                if cls_cmp:
                    cls_ok += 1

            placa_predita = res.get("placa", "")
            placa_bruta = res.get("placa_bruta", placa_predita)
            padrao = "antigo" if tipo_det in {"renavam", "antigo"} else "mercosul"
            validacao_bruta = validar_placa(placa_bruta, padrao=padrao)
            placa_corrigida = corrigir_placa(placa_bruta, padrao=padrao)
            if res.get("valida"):
                validas_regex += 1
                if validacao_bruta is False and placa_corrigida is not False:
                    passou_somente_por_regex += 1

            if comparar_placa_com_rotulo(placa_predita, rotulo):
                ocr_ok += 1
                if modelo_esperado == "mercosul":
                    mercosul_ok += 1
                elif modelo_esperado == "antigo":
                    antigo_ok += 1
        except pipeline.PlacaForaDoCarroException:
            tempos_ms.append((time.perf_counter() - t0) * 1000.0)
            fora_carro += 1
        except ValueError:
            tempos_ms.append((time.perf_counter() - t0) * 1000.0)
            erros_det += 1
        except Exception:
            tempos_ms.append((time.perf_counter() - t0) * 1000.0)
            erros_gerais += 1

    tempo_total_s = time.perf_counter() - t_inicio
    total = len(imagens)
    arr = np.array(tempos_ms, dtype=np.float64) if tempos_ms else np.array([0.0])
    lat_media = float(np.mean(arr))
    lat_std = float(np.std(arr))
    lat_p50 = float(np.percentile(arr, 50))
    lat_p95 = float(np.percentile(arr, 95))
    fps = (1000.0 / lat_media) if lat_media > 0 else 0.0

    return {
        "preset": config["preset"],
        "modo_classificacao": config["modo_classificacao"],
        "imgsz_deteccao": config["imgsz_deteccao"],
        "imgsz_classificacao": config["imgsz_classificacao"],
        "imgsz_ocr": config["imgsz_ocr"],
        "formato": formato,
        "device": device,
        "total_imagens": total,
        "det_ok": det_ok,
        "det_pct": round(100.0 * det_ok / total, 1) if total else 0.0,
        "erros_det": erros_det,
        "fora_carro": fora_carro,
        "erros_gerais": erros_gerais,
        "cls_ok": cls_ok,
        "cls_total": cls_total,
        "cls_pct": round(100.0 * cls_ok / cls_total, 1) if cls_total else 0.0,
        "hsv_aceitos_direto": hsv_aceitos_direto,
        "hsv_fallback_yolo": hsv_fallback_yolo,
        "hsv_direto_pct": round(100.0 * hsv_aceitos_direto / det_ok, 1) if (usar_hsv and det_ok) else 0.0,
        "validas_regex": validas_regex,
        "regex_pct": round(100.0 * validas_regex / det_ok, 1) if det_ok else 0.0,
        "passou_somente_por_regex": passou_somente_por_regex,
        "ocr_ok": ocr_ok,
        "ocr_pct": round(100.0 * ocr_ok / total, 1) if total else 0.0,
        "mercosul_ok": mercosul_ok,
        "mercosul_pct": round(100.0 * mercosul_ok / total_mercosul, 1) if total_mercosul else 0.0,
        "antigo_ok": antigo_ok,
        "antigo_pct": round(100.0 * antigo_ok / total_antigo, 1) if total_antigo else 0.0,
        "tempo_total_s": round(tempo_total_s, 2),
        "latencia_media_ms": round(lat_media, 2),
        "latencia_std_ms": round(lat_std, 2),
        "latencia_p50_ms": round(lat_p50, 2),
        "latencia_p95_ms": round(lat_p95, 2),
        "fps": round(fps, 2),
        "tamanho_modelos_mb": calcular_tamanho_preset_mb(caminhos),
        "ram_rss_mb": medir_ram_rss_mb(),
        "na_fronteira_pareto": False,
    }


def salvar_csv_pareto(registros: list[dict[str, Any]], caminho_csv: str | Path) -> Path:
    """Salva os resultados da grade em CSV padronizado."""
    return salvar_csv_experimento(registros, COLUNAS_CSV, caminho_csv)


def salvar_pacote_experimento_pareto(
    registros: list[dict[str, Any]],
    output_dir: str | Path,
    duracao_execucao_s: float,
    parametros: dict[str, Any],
    data_hora_sobrescrita: str | None = None,
    caminho_csv_legado: str | Path | None = None,
    caminho_json_legado: str | Path | None = None,
    telemetria_hardware: dict[str, Any] | None = None,
    memoria_processo: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """
    Salva o pacote padronizado completo (`pareto_resultados.csv`, `pareto_fronteira.csv`
    e `metadados.json`) e opcionalmente espelha em caminhos legados.
    """
    registros_pareto = calcular_fronteira_pareto(registros)
    fronteira = sorted(
        [
            r for r in registros_pareto
            if r["na_fronteira_pareto"] or (r["preset"] == "M-N-M-M" and r["modo_classificacao"] == "yolo" and r["imgsz_ocr"] == 640)
        ],
        key=lambda x: x["latencia_media_ms"],
    )

    metadados = montar_metadados_experimento(
        experimento_id=EXPERIMENTO_ID,
        script_origem="Benchmark/experimentos/avaliar_pareto.py",
        objetivo=OBJETIVO,
        justificativa=JUSTIFICATIVA_CIENTIFICA,
        metodologia=METODOLOGIA,
        duracao_execucao_s=duracao_execucao_s,
        parametros=parametros,
        origem_dados={
            "configs_avaliadas": len(registros_pareto),
            "memoria_processo": memoria_processo or {},
            "telemetria_hardware": telemetria_hardware or {},
            "pontos_fronteira_pareto": [
                {
                    "preset": r["preset"],
                    "modo_classificacao": r["modo_classificacao"],
                    "imgsz_ocr": r["imgsz_ocr"],
                    "ocr_pct": r["ocr_pct"],
                    "latencia_media_ms": r["latencia_media_ms"],
                    "fps": r["fps"],
                    "tamanho_modelos_mb": r["tamanho_modelos_mb"],
                }
                for r in registros_pareto if r["na_fronteira_pareto"]
            ],
        },
        data_hora_sobrescrita=data_hora_sobrescrita,
    )

    linhas_resultados = anexar_colunas_metadados_csv(registros_pareto, metadados)
    linhas_fronteira = anexar_colunas_metadados_csv(fronteira, metadados)

    pasta = Path(output_dir)
    caminhos_salvos = {
        "resultados_csv": salvar_csv_pareto(linhas_resultados, pasta / "pareto_resultados.csv"),
        "fronteira_csv": salvar_csv_pareto(linhas_fronteira, pasta / "pareto_fronteira.csv"),
        "metadados_json": salvar_metadados_json(metadados, pasta / "metadados.json"),
    }
    if caminho_csv_legado:
        caminhos_salvos["csv_legado"] = salvar_csv_pareto(linhas_resultados, caminho_csv_legado)
    if caminho_json_legado:
        payload = {"metadados": metadados, "resultados": linhas_resultados}
        salvar_metadados_json(payload, caminho_json_legado)
        caminhos_salvos["json_legado"] = Path(caminho_json_legado)
    return caminhos_salvos


def converter_json_para_resultados(
    caminho_json_origem: str | Path,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Converte um JSON já coletado de C4-02 para o formato padronizado CSV + `metadados.json`."""
    origem = Path(caminho_json_origem)
    dados = json.loads(origem.read_text(encoding="utf-8"))
    meta_orig = dados.get("metadados", {})
    resultados = dados.get("resultados", [])
    return salvar_pacote_experimento_pareto(
        registros=resultados,
        output_dir=output_dir,
        duracao_execucao_s=float(meta_orig.get("duracao_parcial_s", 0.0)),
        parametros={
            "formato": meta_orig.get("formato", "pt"),
            "device": meta_orig.get("device", "cpu"),
            "diretorio_imagens": meta_orig.get("diretorio_imagens", "Dataset/Test"),
            "total_imagens": meta_orig.get("total_imagens", 172),
            "origem_conversao": str(origem),
        },
        data_hora_sobrescrita=meta_orig.get("data"),
    )


def criar_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark isolado da Fronteira de Pareto do ANPRPipeline (C4-02)."
    )
    parser.add_argument(
        "--presets",
        nargs="+",
        default=PRESETS_PADRAO,
        help="Lista de presets arquiteturais DET-CLS-MERC-REN (padrão: M-N-M-M S-N-S-S N-N-S-S N-N-N-N).",
    )
    parser.add_argument(
        "--modos",
        nargs="+",
        default=MODOS_PADRAO,
        choices=["yolo", "hsv"],
        help="Modos de classificação avaliados (padrão: yolo hsv).",
    )
    parser.add_argument(
        "--imgsz-ocr",
        nargs="+",
        type=int,
        default=IMGSZ_OCR_PADRAO,
        help="Resoluções de OCR avaliadas (padrão: 640 416 320).",
    )
    parser.add_argument(
        "--imgsz-deteccao",
        type=int,
        default=640,
        help="Resolução fixa de detecção usada na grade (padrão: 640).",
    )
    parser.add_argument(
        "--imgsz-classificacao",
        type=int,
        default=320,
        help="Resolução fixa do classificador YOLO usada na grade (padrão: 320).",
    )
    parser.add_argument(
        "--models-root",
        default="Models/V26",
        help="Diretório raiz das variantes V26 (padrão: Models/V26).",
    )
    parser.add_argument(
        "--formato",
        default="pt",
        choices=["pt", "onnx", "engine", "ncnn"],
        help="Formato dos pesos avaliados (padrão: pt).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Dispositivo de inferência YOLO (padrão: cpu).",
    )
    parser.add_argument(
        "--diretorio",
        default="Dataset/Test",
        help="Diretório das imagens de avaliação (padrão: Dataset/Test).",
    )
    parser.add_argument(
        "--rotulos",
        default="./Dataset/dataset_rotulos.json",
        help="Caminho do JSON de rótulos (padrão: ./Dataset/dataset_rotulos.json).",
    )
    parser.add_argument(
        "--limite",
        type=int,
        default=None,
        help="Limita a quantidade de imagens avaliadas (útil para smoke tests).",
    )
    parser.add_argument(
        "--limiar-cor",
        type=float,
        default=0.85,
        help="Limiar de confiança da classificação por cor HSV antes do fallback YOLO (padrão: 0.85).",
    )
    parser.add_argument(
        "--output-dir",
        default="Benchmark/resultados_experimentos/c4_02_pareto",
        help="Diretório de saída padronizado (CSVs + metadados.json).",
    )
    parser.add_argument(
        "--output-csv",
        default=None,
        help="Caminho opcional adicional para espelhar o CSV completo.",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Caminho opcional adicional para espelhar o JSON completo.",
    )
    parser.add_argument(
        "--converter-json",
        default=None,
        help="Converte um JSON já coletado para CSV + metadados.json sem reexecutar inferência.",
    )
    parser.add_argument(
        "--telemetria",
        default="auto",
        choices=["auto", "tegrastats", "vcgencmd", "thermal_sysfs", "off"],
        help="Backend opcional de telemetria térmica/energética durante o experimento (padrão: auto).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Exibe a grade planejada e valida caminhos sem executar inferência.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = criar_parser()
    args = parser.parse_args(argv)

    if args.converter_json:
        saidas = converter_json_para_resultados(args.converter_json, args.output_dir)
        print(f"[PARETO] JSON convertido para formato padronizado em {args.output_dir}: {list(saidas.values())}")
        return 0

    grade = gerar_grade_experimentos(
        presets=args.presets,
        modos=args.modos,
        imgsz_ocr_lista=args.imgsz_ocr,
        imgsz_deteccao=args.imgsz_deteccao,
        imgsz_classificacao=args.imgsz_classificacao,
    )

    if args.dry_run:
        print(f"[DRY-RUN] {len(grade)} configurações planejadas -> {args.output_dir}:")
        for idx, cfg in enumerate(grade, 1):
            caminhos = resolver_caminhos_preset(
                cfg["preset"],
                models_root=args.models_root,
                formato=args.formato,
            )
            tam_mb = calcular_tamanho_preset_mb(caminhos)
            print(
                f"  [{idx:2d}/{len(grade)}] preset={cfg['preset']} | modo={cfg['modo_classificacao']} | "
                f"imgsz={cfg['imgsz_deteccao']}/{cfg['imgsz_classificacao']}/{cfg['imgsz_ocr']} | "
                f"disco={tam_mb:.2f} MiB"
            )
        return 0

    logging.getLogger().setLevel(logging.WARNING)
    imagens = listar_imagens_avaliacao(args.diretorio, limite=args.limite)
    rotulos = carregar_rotulos(args.rotulos)
    print(
        f"[PARETO] Iniciando {len(grade)} configurações × {len(imagens)} imagens "
        f"(formato={args.formato}, device={args.device}, det={args.imgsz_deteccao}, cls={args.imgsz_classificacao})...",
        flush=True,
    )

    t_global = time.perf_counter()
    resetar_pico_vram()
    registros: list[dict[str, Any]] = []
    preset_anterior: str | None = None
    parametros = {
        "presets": args.presets,
        "modos": args.modos,
        "imgsz_ocr": args.imgsz_ocr,
        "imgsz_deteccao": args.imgsz_deteccao,
        "imgsz_classificacao": args.imgsz_classificacao,
        "formato": args.formato,
        "device": args.device,
        "diretorio_imagens": str(args.diretorio),
        "total_imagens": len(imagens),
        "limiar_cor": args.limiar_cor,
        "telemetria": args.telemetria,
    }

    with ColetorTelemetriaHardware(backend=args.telemetria) as coletor:
        for idx, cfg in enumerate(grade, 1):
            if cfg["preset"] != preset_anterior:
                limpar_cache()
                gc.collect()
                preset_anterior = cfg["preset"]

            reg = avaliar_configuracao(
                cfg,
                imagens=imagens,
                rotulos=rotulos,
                models_root=args.models_root,
                formato=args.formato,
                device=args.device,
                limiar_confianca_cor=args.limiar_cor,
            )
            registros.append(reg)
            duracao_parcial = time.perf_counter() - t_global
            salvar_pacote_experimento_pareto(
                registros=registros,
                output_dir=args.output_dir,
                duracao_execucao_s=duracao_parcial,
                parametros=parametros,
                caminho_csv_legado=args.output_csv,
                caminho_json_legado=args.output_json,
                memoria_processo=medir_memoria_processo(),
            )

            print(
                f"  [{idx:2d}/{len(grade)}] {reg['preset']:7s} | {reg['modo_classificacao']:4s} | "
                f"ocr={reg['imgsz_ocr']:3d} | OCR={reg['ocr_ok']:3d}/{len(imagens)} ({reg['ocr_pct']:4.1f}%) "
                f"[Merc={reg['mercosul_ok']:2d}, Ant={reg['antigo_ok']:2d}, +Regex={reg['passou_somente_por_regex']:2d}] | "
                f"Cls={reg['cls_ok']}/{reg['cls_total']} (HSV={reg['hsv_aceitos_direto']}) | "
                f"Lat={reg['latencia_media_ms']:6.1f} ms (p95={reg['latencia_p95_ms']:6.1f}, {reg['fps']:4.2f} FPS) | "
                f"Disco={reg['tamanho_modelos_mb']:5.2f} MiB | RSS={reg['ram_rss_mb']:6.1f} MiB",
                flush=True,
            )

        telemetria_resumo = coletor.parar()

    salvar_pacote_experimento_pareto(
        registros=registros,
        output_dir=args.output_dir,
        duracao_execucao_s=time.perf_counter() - t_global,
        parametros=parametros,
        caminho_csv_legado=args.output_csv,
        caminho_json_legado=args.output_json,
        telemetria_hardware=telemetria_resumo,
        memoria_processo=medir_memoria_processo(),
    )

    registros_finais = calcular_fronteira_pareto(registros)
    fronteira = [r for r in registros_finais if r["na_fronteira_pareto"]]
    print(f"\n[PARETO] Concluído em {time.perf_counter() - t_global:.2f}s. Pontos na Fronteira ({len(fronteira)}):", flush=True)
    for r in sorted(fronteira, key=lambda x: x["latencia_media_ms"]):
        print(
            f"  * {r['preset']:7s} | {r['modo_classificacao']:4s} | ocr={r['imgsz_ocr']:3d} -> "
            f"OCR={r['ocr_pct']:4.1f}% | Lat={r['latencia_media_ms']:6.1f} ms ({r['fps']:4.2f} FPS) | Disco={r['tamanho_modelos_mb']:5.2f} MiB",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
