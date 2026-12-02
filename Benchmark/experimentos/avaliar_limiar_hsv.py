"""
Benchmark isolado de varredura do ponto ótimo do limiar de confiança HSV (T6-04).

Avalia o compromisso entre acurácia de classificação de padrão (Mercosul vs. Antigo),
acurácia end-to-end, taxa de acionamento do fallback YOLO e latência média da Etapa 2
ao variar ``limiar_confianca_cor`` de 0,00 (HSV puro) até 1,01 (YOLO puro).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

PROJETO_RAIZ = Path(__file__).resolve().parents[2]
if str(PROJETO_RAIZ) not in sys.path:
    sys.path.insert(0, str(PROJETO_RAIZ))

import cv2
import numpy as np

import pipeline
from Benchmark.experimentos.avaliar_pareto import (
    listar_imagens_avaliacao,
    resolver_caminhos_preset,
)
from Benchmark.experimentos.metadados_experimento import (
    COLUNAS_METADADOS_CSV,
    anexar_colunas_metadados_csv,
    montar_metadados_experimento,
    salvar_csv_experimento,
    salvar_metadados_json,
)
from Benchmark.telemetria import ColetorTelemetriaHardware
from Functions.cache_modelos import carregar_modelo_com_cache, limpar_cache
from Functions.classificar_placa_por_cor import classificar_placa_por_cor
from Functions.corrigir_perspectiva import corrigir_perspectiva_placa
from Functions.melhorar_qualidade_placa import aplicar_melhorias_condicionais
from main import (
    carregar_rotulos,
    comparar_modelo_com_rotulo,
    comparar_placa_com_rotulo,
)

EXPERIMENTO_ID = "t6_04_limiar_hsv"
OBJETIVO = (
    "Determinar empiricamente o ponto ótimo do limiar de confiança do classificador "
    "heurístico no espaço HSV (limiar_confianca_cor) sobre as 172 imagens isoladas de "
    "Dataset/Test/, atendendo à recomendação da banca do TCC01."
)
JUSTIFICATIVA_CIENTIFICA = (
    "Na arquitetura híbrida do pipeline, limiares muito baixos enviam amostras ambíguas "
    "diretamente ao OCR errado sem acionar o fallback neural, enquanto limiares próximos "
    "de 1,0 reduzem o ganho computacional da etapa HSV ao acionar o YOLO26-N quase sempre."
)
METODOLOGIA = (
    "Execução única por imagem da Etapa 1 (detecção, validação espacial, retificação e "
    "melhorias condicionais) sem I/O de disco, medição pareada da Etapa 2 via HSV "
    "(classificar_placa_por_cor) e via YOLO26-N (classificar_tipo_placa, imgsz=320), e "
    "avaliação exata dos ramos de OCR resultantes para simular fielmente a regra "
    "if conf_cor >= limiar em toda a grade de limiares [0,00..1,01]."
)

LIMIARES_PADRAO = [
    0.00,
    0.30,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
    1.01,
]

COLUNAS_SWEEP = [
    "limiar_confianca",
    "rotulo_ponto",
    "preset",
    "total_imagens",
    "det_ok",
    "cls_ok",
    "cls_pct",
    "cls_mercosul_ok",
    "cls_mercosul_total",
    "cls_mercosul_pct",
    "cls_antigo_ok",
    "cls_antigo_total",
    "cls_antigo_pct",
    "f1_macro_cls",
    "hsv_aceitos_direto",
    "hsv_fallback_yolo",
    "hsv_direto_pct",
    "fallback_pct",
    "validas_regex",
    "regex_pct",
    "acuracia_e2e_ok",
    "acuracia_e2e_pct",
    "latencia_etapa2_media_ms",
    "latencia_etapa2_p95_ms",
    "reducao_latencia_etapa2_pct",
    "ponto_otimo",
]
COLUNAS_SWEEP_CSV = COLUNAS_SWEEP + COLUNAS_METADADOS_CSV

COLUNAS_DISTRIBUICAO = [
    "imagem",
    "modelo_esperado",
    "det_ok",
    "tipo_cor",
    "conf_cor",
    "pct_azul",
    "tipo_yolo",
    "conf_yolo",
    "cor_correta",
    "yolo_correto",
    "e2e_cor_ok",
    "regex_cor_valida",
    "e2e_yolo_ok",
    "regex_yolo_valida",
    "latencia_hsv_ms",
    "latencia_yolo_ms",
]
COLUNAS_DISTRIBUICAO_CSV = COLUNAS_DISTRIBUICAO + COLUNAS_METADADOS_CSV


def _normalizar_modelo_esperado(rotulo: dict[str, Any] | None) -> str | None:
    """Extrai o padrão esperado ('mercosul' ou 'antigo') para estatísticas por classe."""
    if not isinstance(rotulo, dict):
        return None
    modelo = rotulo.get("modelo")
    if isinstance(modelo, list):
        valores = [str(m).strip().lower() for m in modelo if str(m).strip()]
        if not valores:
            return None
        primeiro = valores[0]
    else:
        primeiro = str(modelo or "").strip().lower()
    if primeiro in {"antigo", "renavam"}:
        return "antigo"
    if primeiro in {"mercosul", "piv"}:
        return "mercosul"
    return None


def _f1_binario(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    if denom <= 0:
        return 0.0
    return (2.0 * tp) / denom


def avaliar_grade_limiares(
    registros_imagens: list[dict[str, Any]],
    limiares: list[float] | tuple[float, ...],
    preset: str = "M-N-M-M",
) -> list[dict[str, Any]]:
    """
    Calcula métricas de classificação, fallback, OCR E2E e latência da Etapa 2
    para cada limiar sobre os registros pareados por imagem.
    """
    total_imagens = len(registros_imagens)
    validos = [r for r in registros_imagens if bool(r.get("det_ok"))]
    det_ok = len(validos)

    if det_ok > 0:
        lats_yolo_puro = [float(r["latencia_yolo_ms"]) for r in validos]
        lat_yolo_puro_media = float(np.mean(lats_yolo_puro))
    else:
        lat_yolo_puro_media = 0.0

    resultados: list[dict[str, Any]] = []
    for limiar in limiares:
        tau = float(limiar)
        is_yolo_puro = tau > 1.0
        if is_yolo_puro:
            rotulo_ponto = "yolo_puro"
        elif tau <= 0.0:
            rotulo_ponto = "hsv_puro (0,00)"
        else:
            rotulo_ponto = f"{tau:.2f}"

        cls_ok = 0
        cls_mercosul_ok = 0
        cls_mercosul_total = 0
        cls_antigo_ok = 0
        cls_antigo_total = 0
        tp_merc = 0
        fp_merc = 0
        fn_merc = 0
        tp_ant = 0
        fp_ant = 0
        fn_ant = 0

        hsv_direto = 0
        fallback_yolo = 0
        validas_regex = 0
        e2e_ok = 0
        latencias_ms: list[float] = []

        for item in validos:
            esperado = item.get("modelo_esperado")
            conf_cor = float(item.get("conf_cor") or 0.0)
            tipo_cor = str(item.get("tipo_cor") or "").strip().lower()
            tipo_yolo = str(item.get("tipo_yolo") or "").strip().lower()

            if is_yolo_puro:
                fallback_yolo += 1
                tipo_escolhido = tipo_yolo
                cls_acertou = bool(item.get("yolo_correto"))
                e2e_acertou = bool(item.get("e2e_yolo_ok"))
                regex_val = bool(item.get("regex_yolo_valida"))
                lat_ms = float(item.get("latencia_yolo_ms") or 0.0)
            elif conf_cor >= tau:
                hsv_direto += 1
                tipo_escolhido = tipo_cor
                cls_acertou = bool(item.get("cor_correta"))
                e2e_acertou = bool(item.get("e2e_cor_ok"))
                regex_val = bool(item.get("regex_cor_valida"))
                lat_ms = float(item.get("latencia_hsv_ms") or 0.0)
            else:
                fallback_yolo += 1
                tipo_escolhido = tipo_yolo
                cls_acertou = bool(item.get("yolo_correto"))
                e2e_acertou = bool(item.get("e2e_yolo_ok"))
                regex_val = bool(item.get("regex_yolo_valida"))
                lat_ms = float(item.get("latencia_hsv_ms") or 0.0) + float(
                    item.get("latencia_yolo_ms") or 0.0
                )

            latencias_ms.append(lat_ms)
            if cls_acertou:
                cls_ok += 1
            if regex_val:
                validas_regex += 1
            if e2e_acertou:
                e2e_ok += 1

            if esperado == "mercosul":
                cls_mercosul_total += 1
                if cls_acertou:
                    cls_mercosul_ok += 1
                if tipo_escolhido == "mercosul":
                    tp_merc += 1
                    fn_ant += 0
                else:
                    fn_merc += 1
                    fp_ant += 1
            elif esperado == "antigo":
                cls_antigo_total += 1
                if cls_acertou:
                    cls_antigo_ok += 1
                if tipo_escolhido == "antigo":
                    tp_ant += 1
                else:
                    fn_ant += 1
                    fp_merc += 1

        f1_merc = _f1_binario(tp_merc, fp_merc, fn_merc)
        f1_ant = _f1_binario(tp_ant, fp_ant, fn_ant)
        f1_macro = 0.5 * (f1_merc + f1_ant) if (cls_mercosul_total + cls_antigo_total) > 0 else 0.0

        lat_media = float(np.mean(latencias_ms)) if latencias_ms else 0.0
        lat_p95 = float(np.percentile(latencias_ms, 95)) if latencias_ms else 0.0
        reducao_pct = (
            ((lat_yolo_puro_media - lat_media) / lat_yolo_puro_media) * 100.0
            if lat_yolo_puro_media > 0.0
            else 0.0
        )

        resultados.append(
            {
                "limiar_confianca": round(tau, 4),
                "rotulo_ponto": rotulo_ponto,
                "preset": preset,
                "total_imagens": total_imagens,
                "det_ok": det_ok,
                "cls_ok": cls_ok,
                "cls_pct": round((cls_ok / det_ok * 100.0) if det_ok else 0.0, 2),
                "cls_mercosul_ok": cls_mercosul_ok,
                "cls_mercosul_total": cls_mercosul_total,
                "cls_mercosul_pct": round(
                    (cls_mercosul_ok / cls_mercosul_total * 100.0) if cls_mercosul_total else 0.0,
                    2,
                ),
                "cls_antigo_ok": cls_antigo_ok,
                "cls_antigo_total": cls_antigo_total,
                "cls_antigo_pct": round(
                    (cls_antigo_ok / cls_antigo_total * 100.0) if cls_antigo_total else 0.0,
                    2,
                ),
                "f1_macro_cls": round(f1_macro * 100.0, 2),
                "hsv_aceitos_direto": hsv_direto,
                "hsv_fallback_yolo": fallback_yolo,
                "hsv_direto_pct": round((hsv_direto / det_ok * 100.0) if det_ok else 0.0, 2),
                "fallback_pct": round((fallback_yolo / det_ok * 100.0) if det_ok else 0.0, 2),
                "validas_regex": validas_regex,
                "regex_pct": round((validas_regex / det_ok * 100.0) if det_ok else 0.0, 2),
                "acuracia_e2e_ok": e2e_ok,
                "acuracia_e2e_pct": round((e2e_ok / total_imagens * 100.0) if total_imagens else 0.0, 2),
                "latencia_etapa2_media_ms": round(lat_media, 4),
                "latencia_etapa2_p95_ms": round(lat_p95, 4),
                "reducao_latencia_etapa2_pct": round(reducao_pct, 2),
                "ponto_otimo": False,
            }
        )

    candidatos_hibridos = [r for r in resultados if float(r["limiar_confianca"]) <= 1.0]
    if candidatos_hibridos:
        melhor = max(
            candidatos_hibridos,
            key=lambda r: (
                float(r["cls_pct"]),
                float(r["acuracia_e2e_pct"]),
                float(r["f1_macro_cls"]),
                -float(r["latencia_etapa2_media_ms"]),
                -abs(float(r["limiar_confianca"]) - 0.80),
            ),
        )
        melhor["ponto_otimo"] = True

    return resultados


def coletar_dados_pareados_imagens(
    imagens: list[Path],
    rotulos: dict[str, Any],
    preset: str = "M-N-M-M",
    models_root: str | Path = "Models/V26",
    formato: str = "pt",
    device: str = "cpu",
    imgsz_deteccao: int = 640,
    imgsz_classificacao: int = 320,
    imgsz_ocr: int = 640,
) -> list[dict[str, Any]]:
    """Executa uma passada pareada completa coletando métricas HSV, YOLO e OCR."""
    caminhos = resolver_caminhos_preset(preset, models_root=models_root, formato=formato)
    modelo_det = carregar_modelo_com_cache(caminhos["detection"], task="detect")
    modelo_cls = carregar_modelo_com_cache(caminhos["classification"], task="classify")
    modelo_piv = carregar_modelo_com_cache(caminhos["mercosur"], task="detect")
    modelo_ren = carregar_modelo_com_cache(caminhos["renavam"], task="detect")

    if imagens:
        try:
            img0 = cv2.imread(str(imagens[0]))
            if img0 is not None:
                crop0, _, _, conf0 = pipeline.detectar_e_validar_placa(
                    img0, modelo_det, salvar_resultados=False, device=device, imgsz=imgsz_deteccao
                )
                crop0 = corrigir_perspectiva_placa(crop0, aplicar_sempre=False, threshold_angulo=3.0, debug=False)
                crop0 = aplicar_melhorias_condicionais(crop0, conf0)
                classificar_placa_por_cor(crop0)
                pipeline.classificar_tipo_placa(crop0, modelo_cls, device=device, imgsz=imgsz_classificacao)
                pipeline.detectar_e_ler_caracteres(
                    crop0, "mercosul", modelo_piv, modelo_ren, salvar_resultados=False, device=device, imgsz=imgsz_ocr
                )
                pipeline.detectar_e_ler_caracteres(
                    crop0, "antigo", modelo_piv, modelo_ren, salvar_resultados=False, device=device, imgsz=imgsz_ocr
                )
        except Exception:
            pass

    registros: list[dict[str, Any]] = []
    for p in imagens:
        rotulo = rotulos.get(p.name)
        modelo_esperado = _normalizar_modelo_esperado(rotulo)
        base = {
            "imagem": p.name,
            "modelo_esperado": modelo_esperado or "",
            "det_ok": False,
            "tipo_cor": "",
            "conf_cor": 0.0,
            "pct_azul": 0.0,
            "tipo_yolo": "",
            "conf_yolo": 0.0,
            "cor_correta": False,
            "yolo_correto": False,
            "e2e_cor_ok": False,
            "regex_cor_valida": False,
            "e2e_yolo_ok": False,
            "regex_yolo_valida": False,
            "latencia_hsv_ms": 0.0,
            "latencia_yolo_ms": 0.0,
        }

        img = cv2.imread(str(p))
        if img is None:
            registros.append(base)
            continue

        try:
            img_placa, _, _, conf_det = pipeline.detectar_e_validar_placa(
                img,
                modelo_det,
                salvar_resultados=False,
                device=device,
                imgsz=imgsz_deteccao,
            )
            img_proc = corrigir_perspectiva_placa(
                img_placa, aplicar_sempre=False, threshold_angulo=3.0, debug=False
            )
            img_proc = aplicar_melhorias_condicionais(img_proc, conf_det)
        except Exception:
            registros.append(base)
            continue

        t0 = time.perf_counter()
        tipo_cor, conf_cor, pct_azul = classificar_placa_por_cor(img_proc)
        t_hsv_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        tipo_yolo, conf_yolo = pipeline.classificar_tipo_placa(
            img_proc, modelo_cls, device=device, imgsz=imgsz_classificacao
        )
        t_yolo_ms = (time.perf_counter() - t1) * 1000.0

        tipo_cor_norm = str(tipo_cor).strip().lower()
        tipo_yolo_norm = str(tipo_yolo).strip().lower()

        placa_cor, valida_cor, _, _ = pipeline.detectar_e_ler_caracteres(
            img_proc,
            tipo_cor_norm,
            modelo_piv,
            modelo_ren,
            salvar_resultados=False,
            device=device,
            imgsz=imgsz_ocr,
        )
        if tipo_yolo_norm == tipo_cor_norm:
            placa_yolo, valida_yolo = placa_cor, valida_cor
        else:
            placa_yolo, valida_yolo, _, _ = pipeline.detectar_e_ler_caracteres(
                img_proc,
                tipo_yolo_norm,
                modelo_piv,
                modelo_ren,
                salvar_resultados=False,
                device=device,
                imgsz=imgsz_ocr,
            )

        cor_correta = bool(comparar_modelo_com_rotulo(tipo_cor_norm, rotulo)) if rotulo else False
        yolo_correto = bool(comparar_modelo_com_rotulo(tipo_yolo_norm, rotulo)) if rotulo else False
        e2e_cor_ok = bool(comparar_placa_com_rotulo(placa_cor, rotulo)) if rotulo else False
        e2e_yolo_ok = bool(comparar_placa_com_rotulo(placa_yolo, rotulo)) if rotulo else False

        base.update(
            {
                "det_ok": True,
                "tipo_cor": tipo_cor_norm,
                "conf_cor": round(float(conf_cor), 4),
                "pct_azul": round(float(pct_azul), 2),
                "tipo_yolo": tipo_yolo_norm,
                "conf_yolo": round(float(conf_yolo), 4),
                "cor_correta": cor_correta,
                "yolo_correto": yolo_correto,
                "e2e_cor_ok": e2e_cor_ok,
                "regex_cor_valida": bool(valida_cor),
                "e2e_yolo_ok": e2e_yolo_ok,
                "regex_yolo_valida": bool(valida_yolo),
                "latencia_hsv_ms": round(t_hsv_ms, 4),
                "latencia_yolo_ms": round(t_yolo_ms, 4),
            }
        )
        registros.append(base)

    limpar_cache()
    return registros


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Varredura do ponto ótimo do limiar HSV (T6-04)."
    )
    parser.add_argument("--preset", default="M-N-M-M")
    parser.add_argument(
        "--limiares",
        default=",".join(f"{x:.2f}" for x in LIMIARES_PADRAO),
        help="Lista separada por vírgulas dos limiares a avaliar (ex.: 0.00,0.50,...,1.01).",
    )
    parser.add_argument("--imgsz-deteccao", type=int, default=640)
    parser.add_argument("--imgsz-classificacao", type=int, default=320)
    parser.add_argument("--imgsz-ocr", type=int, default=640)
    parser.add_argument("--models-root", default="Models/V26")
    parser.add_argument("--formato", default="pt", choices=["pt", "onnx", "ncnn", "engine"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dataset-dir", default="Dataset/Test")
    parser.add_argument("--rotulos", default="Dataset/dataset_rotulos.json")
    parser.add_argument(
        "--saida-dir",
        default="Benchmark/resultados_experimentos/t6_04_limiar_hsv",
    )
    parser.add_argument(
        "--telemetria",
        default="auto",
        choices=["auto", "off", "tegrastats", "vcgencmd", "thermal_sysfs"],
    )
    parser.add_argument("--limite", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    limiares = [float(x.strip()) for x in str(args.limiares).split(",") if x.strip()]
    imagens = listar_imagens_avaliacao(args.dataset_dir, limite=args.limite)
    rotulos = carregar_rotulos(args.rotulos)

    if args.dry_run:
        caminhos = resolver_caminhos_preset(
            args.preset, models_root=args.models_root, formato=args.formato
        )
        print(
            f"[DRY-RUN] {EXPERIMENTO_ID}: preset={args.preset} | imagens={len(imagens)} "
            f"| limiares={len(limiares)} ({limiares[0]:.2f}..{limiares[-1]:.2f}) "
            f"| modelos={list(caminhos.values())}"
        )
        return 0

    coletor = ColetorTelemetriaHardware(backend=args.telemetria)
    coletor.iniciar()
    t0 = time.perf_counter()
    try:
        registros_img = coletar_dados_pareados_imagens(
            imagens=imagens,
            rotulos=rotulos,
            preset=args.preset,
            models_root=args.models_root,
            formato=args.formato,
            device=args.device,
            imgsz_deteccao=args.imgsz_deteccao,
            imgsz_classificacao=args.imgsz_classificacao,
            imgsz_ocr=args.imgsz_ocr,
        )
    finally:
        telemetria_resumo = coletor.parar()
    duracao_s = time.perf_counter() - t0

    tabela_sweep = avaliar_grade_limiares(registros_img, limiares, preset=args.preset)
    saida_dir = Path(args.saida_dir)
    metadados = montar_metadados_experimento(
        experimento_id=EXPERIMENTO_ID,
        script_origem="Benchmark/experimentos/avaliar_limiar_hsv.py",
        objetivo=OBJETIVO,
        justificativa=JUSTIFICATIVA_CIENTIFICA,
        metodologia=METODOLOGIA,
        duracao_execucao_s=duracao_s,
        parametros={
            "preset": args.preset,
            "formato": args.formato,
            "device": args.device,
            "imgsz_deteccao": args.imgsz_deteccao,
            "imgsz_classificacao": args.imgsz_classificacao,
            "imgsz_ocr": args.imgsz_ocr,
            "limiares": limiares,
            "telemetria": telemetria_resumo,
        },
        origem_dados={
            "dataset_dir": str(args.dataset_dir),
            "rotulos": str(args.rotulos),
            "total_imagens": len(imagens),
        },
    )

    sweep_csv = anexar_colunas_metadados_csv(tabela_sweep, metadados)
    dist_csv = anexar_colunas_metadados_csv(registros_img, metadados)

    salvar_csv_experimento(sweep_csv, COLUNAS_SWEEP_CSV, saida_dir / "sweep_limiar_hsv.csv")
    salvar_csv_experimento(
        dist_csv, COLUNAS_DISTRIBUICAO_CSV, saida_dir / "distribuicao_hsv_por_imagem.csv"
    )
    salvar_metadados_json(metadados, saida_dir / "metadados.json")

    otimo = next((r for r in tabela_sweep if r["ponto_otimo"]), None)
    print(f"Concluído em {duracao_s:.2f}s | Saída: {saida_dir}")
    if otimo:
        print(
            f"Ponto ótimo HSV: limiar={otimo['rotulo_ponto']} | "
            f"cls={otimo['cls_pct']}% ({otimo['cls_ok']}/{otimo['det_ok']}) | "
            f"E2E={otimo['acuracia_e2e_pct']}% | fallback={otimo['fallback_pct']}% | "
            f"lat2={otimo['latencia_etapa2_media_ms']:.4f} ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
