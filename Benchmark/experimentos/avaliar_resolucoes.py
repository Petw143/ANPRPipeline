"""
Benchmark isolado para o estudo empírico de resoluções `imgsz` por etapa (C4-01).

Avalia de forma controlada (one-factor-at-a-time + combinações end-to-end) o
impacto de `imgsz_deteccao`, `imgsz_classificacao` e `imgsz_ocr` nas 172 imagens
de Dataset/Test/, gerando CSVs padronizados e `metadados.json`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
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
from Benchmark.experimentos.metadados_experimento import (
    COLUNAS_METADADOS_CSV,
    anexar_colunas_metadados_csv,
    montar_metadados_experimento,
    salvar_csv_experimento,
    salvar_metadados_json,
)
from Functions.cache_modelos import carregar_modelo_com_cache
from Functions.corrigir_perspectiva import corrigir_perspectiva_placa
from Functions.melhorar_qualidade_placa import aplicar_melhorias_condicionais
from main import (
    carregar_rotulos,
    comparar_modelo_com_rotulo,
    comparar_placa_com_rotulo,
)

EXPERIMENTO_ID = "c4_01_resolucoes"
OBJETIVO = (
    "Avaliar empiricamente o impacto da resolução de entrada (`imgsz`) em cada etapa "
    "do pipeline (detecção, classificação Mercosul/Antigo e OCR), cruzando geometria real "
    "dos crops com acurácia, latência e FLOPs relativos $(r/r_0)^2$."
)
JUSTIFICATIVA_CIENTIFICA = (
    "Inferir crops de ~320×148 px com imgsz_ocr=640 força reamostragem artificial 2× "
    "(4× mais pixels/FLOPs), enquanto reduzir demais a detecção ou o classificador pode "
    "apagar placas pequenas ou a faixa azul do Mercosul. A medição controlada por etapa "
    "fundamenta objetivamente a escolha da resolução de cada estágio no artigo."
)
METODOLOGIA = (
    "Estudo one-factor-at-a-time (OFAT) nas 172 imagens de Dataset/Test/ (.pt FP32 M-N-M-M, "
    "modo_embarcado=True) com warmup prévio por ponto: (1) caracterização geométrica dos "
    "170 crops crus vs. pós-upscale; (2) sweep cls [320,224,160,128]; (3) sweep ocr "
    "[640,512,416,320,256] separado em Mercosul vs. Antigo; (4) sweep det [640,512,416,320]; "
    "(5) validação direta end-to-end das combinações candidatas via pipeline.processar_placa()."
)

COLUNAS_GEOMETRIA = [
    "metrica",
    "min",
    "p25",
    "mediana",
    "media",
    "p75",
    "p95",
    "max",
    "placas_detectadas",
    "submetidas_upscale",
    "submetidas_upscale_pct",
] + COLUNAS_METADADOS_CSV

COLUNAS_CLS = [
    "imgsz",
    "cls_ok",
    "cls_total",
    "cls_pct",
    "erros_mercosul_para_antigo",
    "erros_antigo_para_mercosul",
    "conf_media",
    "latencia_media_ms",
    "latencia_p50_ms",
    "latencia_p95_ms",
    "speedup_etapa",
    "flops_relativos",
] + COLUNAS_METADADOS_CSV

COLUNAS_OCR = [
    "imgsz",
    "ocr_ok",
    "ocr_pct_172",
    "mercosul_ok",
    "mercosul_pct",
    "antigo_ok",
    "antigo_pct",
    "validas_regex",
    "regex_pct",
    "conf_media",
    "latencia_media_ms",
    "latencia_p50_ms",
    "latencia_p95_ms",
    "speedup_etapa",
    "flops_relativos",
] + COLUNAS_METADADOS_CSV

COLUNAS_DET = [
    "imgsz",
    "det_ok",
    "det_pct",
    "erros_det",
    "fora_carro",
    "cls_ok",
    "cls_total",
    "cls_pct",
    "ocr_ok",
    "ocr_pct",
    "mercosul_ok",
    "mercosul_pct",
    "antigo_ok",
    "antigo_pct",
    "latencia_etapa_det_media_ms",
    "latencia_etapa_det_p95_ms",
    "latencia_e2e_media_ms",
    "latencia_e2e_p50_ms",
    "latencia_e2e_p95_ms",
    "fps",
    "speedup_etapa_det",
    "speedup_e2e",
    "flops_relativos",
] + COLUNAS_METADADOS_CSV

COLUNAS_E2E = [
    "perfil",
    "imgsz_det",
    "imgsz_cls",
    "imgsz_ocr",
    "det_ok",
    "det_pct",
    "cls_ok",
    "cls_total",
    "cls_pct",
    "validas_regex",
    "regex_pct",
    "ocr_ok",
    "ocr_pct",
    "mercosul_ok",
    "mercosul_pct",
    "antigo_ok",
    "antigo_pct",
    "tempo_total_s",
    "latencia_media_ms",
    "latencia_p50_ms",
    "latencia_p95_ms",
    "fps",
    "speedup_e2e",
] + COLUNAS_METADADOS_CSV


def estatisticas_vetor(vals: list[float]) -> dict[str, float]:
    """Calcula resumo estatístico (mínimo, quartis, média, p95 e máximo)."""
    if not vals:
        return {"min": 0.0, "p25": 0.0, "mediana": 0.0, "media": 0.0, "p75": 0.0, "p95": 0.0, "max": 0.0}
    arr = np.array(vals, dtype=np.float64)
    return {
        "min": round(float(np.min(arr)), 2),
        "p25": round(float(np.percentile(arr, 25)), 2),
        "mediana": round(float(np.percentile(arr, 50)), 2),
        "media": round(float(np.mean(arr)), 2),
        "p75": round(float(np.percentile(arr, 75)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "max": round(float(np.max(arr)), 2),
    }


def _listar_imagens(diretorio: str | Path, limite: int | None = None) -> list[Path]:
    pasta = Path(diretorio)
    if not pasta.is_dir():
        raise FileNotFoundError(f"Diretório de imagens não encontrado: {pasta}")
    exts = {".jpg", ".jpeg", ".png"}
    arquivos = sorted(
        [p for p in pasta.iterdir() if p.is_file() and p.suffix.lower() in exts],
        key=lambda p: (0, int(p.stem)) if p.stem.isdigit() else (1, p.name),
    )
    return arquivos[:limite] if limite is not None else arquivos


def _avaliar_e2e_config(
    imagens: list[Path],
    rotulos: dict[str, Any],
    imgsz_det: int,
    imgsz_cls: int,
    imgsz_ocr: int,
    device: str = "cpu",
) -> dict[str, Any]:
    if imagens:
        try:
            pipeline.processar_placa(
                str(imagens[0]),
                modo_embarcado=True,
                device=device,
                imgsz_deteccao=imgsz_det,
                imgsz_classificacao=imgsz_cls,
                imgsz_ocr=imgsz_ocr,
            )
        except Exception:
            pass

    det_ok = erros_det = fora_carro = erros_gerais = 0
    cls_ok = cls_total = ocr_ok = mercosul_ok = antigo_ok = validas_regex = 0
    tempos_ms: list[float] = []

    t_inicio = time.perf_counter()
    for p in imagens:
        rot = rotulos.get(p.name)
        mod_esp = rot.get("modelo") if isinstance(rot, dict) else None
        t0 = time.perf_counter()
        try:
            res = pipeline.processar_placa(
                str(p),
                modo_embarcado=True,
                device=device,
                imgsz_deteccao=imgsz_det,
                imgsz_classificacao=imgsz_cls,
                imgsz_ocr=imgsz_ocr,
            )
            tempos_ms.append((time.perf_counter() - t0) * 1000.0)
            det_ok += 1
            if res.get("valida"):
                validas_regex += 1
            cls_cmp = comparar_modelo_com_rotulo(res.get("tipo"), rot)
            if cls_cmp is not None:
                cls_total += 1
                if cls_cmp:
                    cls_ok += 1
            if comparar_placa_com_rotulo(res.get("placa", ""), rot):
                ocr_ok += 1
                if mod_esp == "mercosul":
                    mercosul_ok += 1
                elif mod_esp == "antigo":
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
    stats = estatisticas_vetor(tempos_ms)
    total = len(imagens)
    return {
        "config": {"det": imgsz_det, "cls": imgsz_cls, "ocr": imgsz_ocr},
        "total": total,
        "det_ok": det_ok,
        "det_pct": round(100.0 * det_ok / total, 1) if total else 0.0,
        "erros_det": erros_det,
        "fora_carro": fora_carro,
        "erros_gerais": erros_gerais,
        "cls_ok": cls_ok,
        "cls_total": cls_total,
        "cls_pct": round(100.0 * cls_ok / cls_total, 1) if cls_total else 0.0,
        "validas_regex": validas_regex,
        "regex_pct": round(100.0 * validas_regex / det_ok, 1) if det_ok else 0.0,
        "ocr_ok": ocr_ok,
        "ocr_pct": round(100.0 * ocr_ok / total, 1) if total else 0.0,
        "mercosul_ok": mercosul_ok,
        "mercosul_pct": round(100.0 * mercosul_ok / 71, 1),
        "antigo_ok": antigo_ok,
        "antigo_pct": round(100.0 * antigo_ok / 100, 1),
        "tempo_total_s": round(tempo_total_s, 2),
        "latencia_ms": stats,
        "fps": round(1000.0 / stats["media"], 2) if stats["media"] > 0 else 0.0,
    }


def executar_estudo_completo(
    diretorio_imagens: str | Path = "Dataset/Test",
    caminho_rotulos: str | Path = "./Dataset/dataset_rotulos.json",
    device: str = "cpu",
    limite: int | None = None,
) -> dict[str, Any]:
    """Executa todas as etapas empíricas de C4-01 e retorna o dicionário bruto consolidado."""
    logging.getLogger().setLevel(logging.WARNING)
    t0_estudo = time.perf_counter()
    imagens = _listar_imagens(diretorio_imagens, limite=limite)
    rotulos = carregar_rotulos(str(caminho_rotulos))

    modelo_det = carregar_modelo_com_cache("Models/V26/V26Medium/detection.pt", task="detect")
    modelo_cls = carregar_modelo_com_cache("Models/V26/V26Nano/classification.pt", task="classify")
    modelo_piv = carregar_modelo_com_cache("Models/V26/V26Medium/mercosur.pt", task="detect")
    modelo_ren = carregar_modelo_com_cache("Models/V26/V26Medium/renavam.pt", task="detect")

    baseline_e2e = _avaliar_e2e_config(imagens, rotulos, 640, 320, 640, device=device)

    crops_base = []
    larg_cru, alt_cru, larg_proc, alt_proc, areas_rel = [], [], [], [], []
    upscaled = 0
    for p in imagens:
        img = cv2.imread(str(p))
        try:
            crop_cru, placa_bbox, _, conf_det = pipeline.detectar_e_validar_placa(
                img, modelo_det, salvar_resultados=False, device=device, imgsz=640
            )
        except Exception:
            continue
        hc, wc = crop_cru.shape[:2]
        larg_cru.append(float(wc))
        alt_cru.append(float(hc))
        hi, wi = img.shape[:2]
        areas_rel.append(((placa_bbox[2] - placa_bbox[0]) * (placa_bbox[3] - placa_bbox[1])) / float(wi * hi) * 100.0)
        if wc < 200 or hc < 60 or conf_det < 0.75:
            upscaled += 1
        crop_proc = corrigir_perspectiva_placa(crop_cru, aplicar_sempre=False, threshold_angulo=3.0, debug=False)
        crop_proc = aplicar_melhorias_condicionais(crop_proc, conf_det)
        hp, wp = crop_proc.shape[:2]
        larg_proc.append(float(wp))
        alt_proc.append(float(hp))
        tipo_cls320, _ = pipeline.classificar_tipo_placa(crop_proc, modelo_cls, device=device, imgsz=320)
        crops_base.append({"nome": p.name, "crop_proc": crop_proc, "rotulo": rotulos.get(p.name), "tipo_cls320": tipo_cls320})

    geometria = {
        "placas_detectadas_det640": len(crops_base),
        "submetidas_upscale_melhorias": upscaled,
        "submetidas_upscale_pct": round(100.0 * upscaled / len(crops_base), 1) if crops_base else 0.0,
        "area_placa_sobre_imagem_pct": estatisticas_vetor(areas_rel),
        "crop_cru_largura_px": estatisticas_vetor(larg_cru),
        "crop_cru_altura_px": estatisticas_vetor(alt_cru),
        "crop_proc_largura_px": estatisticas_vetor(larg_proc),
        "crop_proc_altura_px": estatisticas_vetor(alt_proc),
    }

    sweep_cls = []
    lat_cls_base = None
    for res_cls in (320, 224, 160, 128):
        if crops_base:
            pipeline.classificar_tipo_placa(crops_base[0]["crop_proc"], modelo_cls, device=device, imgsz=res_cls)
        ok = total_eval = err_m2a = err_a2m = 0
        confs, ts = [], []
        for item in crops_base:
            t0 = time.perf_counter()
            tipo_pred, conf = pipeline.classificar_tipo_placa(item["crop_proc"], modelo_cls, device=device, imgsz=res_cls)
            ts.append((time.perf_counter() - t0) * 1000.0)
            confs.append(conf)
            cmp = comparar_modelo_com_rotulo(tipo_pred, item["rotulo"])
            if cmp is not None:
                total_eval += 1
                if cmp:
                    ok += 1
                else:
                    esp = item["rotulo"].get("modelo") if isinstance(item["rotulo"], dict) else None
                    if esp == "mercosul":
                        err_m2a += 1
                    elif esp == "antigo":
                        err_a2m += 1
        st = estatisticas_vetor(ts)
        if lat_cls_base is None:
            lat_cls_base = st["media"]
        sweep_cls.append({
            "imgsz": res_cls,
            "cls_ok": ok,
            "cls_total": total_eval,
            "cls_pct": round(100.0 * ok / total_eval, 1) if total_eval else 0.0,
            "erros_mercosul_para_antigo": err_m2a,
            "erros_antigo_para_mercosul": err_a2m,
            "conf_media": round(float(np.mean(confs)), 4) if confs else 0.0,
            "latencia_ms": st,
            "speedup_etapa": round(lat_cls_base / st["media"], 2) if st["media"] > 0 else 0.0,
            "flops_relativos": round((res_cls / 320.0) ** 2, 3),
        })

    sweep_ocr = []
    lat_ocr_base = None
    for res_ocr in (640, 512, 416, 320, 256):
        for item_w in crops_base[:5]:
            pipeline.detectar_e_ler_caracteres(
                item_w["crop_proc"], item_w["tipo_cls320"], modelo_piv, modelo_ren,
                salvar_resultados=False, device=device, imgsz=res_ocr
            )
        ocr_ok = merc_ok = ant_ok = validas = 0
        confs, ts = [], []
        for item in crops_base:
            t0 = time.perf_counter()
            placa_final, valida, conf_media, _ = pipeline.detectar_e_ler_caracteres(
                item["crop_proc"], item["tipo_cls320"], modelo_piv, modelo_ren,
                salvar_resultados=False, device=device, imgsz=res_ocr
            )
            ts.append((time.perf_counter() - t0) * 1000.0)
            if conf_media > 0:
                confs.append(conf_media)
            if valida:
                validas += 1
            if comparar_placa_com_rotulo(placa_final, item["rotulo"]):
                ocr_ok += 1
                esp = item["rotulo"].get("modelo") if isinstance(item["rotulo"], dict) else None
                if esp == "mercosul":
                    merc_ok += 1
                elif esp == "antigo":
                    ant_ok += 1
        st = estatisticas_vetor(ts)
        if lat_ocr_base is None:
            lat_ocr_base = st["media"]
        sweep_ocr.append({
            "imgsz": res_ocr,
            "ocr_ok": ocr_ok,
            "ocr_pct_172": round(100.0 * ocr_ok / len(imagens), 1) if imagens else 0.0,
            "mercosul_ok": merc_ok,
            "mercosul_pct": round(100.0 * merc_ok / 71, 1),
            "antigo_ok": ant_ok,
            "antigo_pct": round(100.0 * ant_ok / 100, 1),
            "validas_regex": validas,
            "regex_pct": round(100.0 * validas / len(crops_base), 1) if crops_base else 0.0,
            "conf_media": round(float(np.mean(confs)), 4) if confs else 0.0,
            "latencia_ms": st,
            "speedup_etapa": round(lat_ocr_base / st["media"], 2) if st["media"] > 0 else 0.0,
            "flops_relativos": round((res_ocr / 640.0) ** 2, 3),
        })

    sweep_det = []
    e2e_cache: dict[tuple[int, int, int], dict[str, Any]] = {(640, 320, 640): baseline_e2e}
    lat_det_base = None
    for res_det in (640, 512, 416, 320):
        res_e2e = e2e_cache.get((res_det, 320, 640)) or _avaliar_e2e_config(imagens, rotulos, res_det, 320, 640, device=device)
        e2e_cache[(res_det, 320, 640)] = res_e2e
        if imagens:
            modelo_det(cv2.imread(str(imagens[0])), verbose=False, device=device, imgsz=res_det)
        ts_det = []
        for p in imagens:
            im = cv2.imread(str(p))
            t0 = time.perf_counter()
            modelo_det(im, verbose=False, device=device, imgsz=res_det)
            ts_det.append((time.perf_counter() - t0) * 1000.0)
        st_det = estatisticas_vetor(ts_det)
        if lat_det_base is None:
            lat_det_base = st_det["media"]
        entrada_det = dict(res_e2e)
        entrada_det.update({
            "imgsz": res_det,
            "latencia_etapa_det_ms": st_det,
            "speedup_etapa_det": round(lat_det_base / st_det["media"], 2) if st_det["media"] > 0 else 0.0,
            "speedup_e2e": round(baseline_e2e["latencia_ms"]["media"] / res_e2e["latencia_ms"]["media"], 2),
            "flops_relativos": round((res_det / 640.0) ** 2, 3),
        })
        sweep_det.append(entrada_det)

    combinacoes_e2e = [dict(baseline_e2e, perfil="baseline_640_320_640", speedup_e2e=1.0)]
    for d, c, o in ((640, 224, 512), (640, 224, 416), (512, 224, 416), (416, 160, 320)):
        r = _avaliar_e2e_config(imagens, rotulos, d, c, o, device=device)
        combinacoes_e2e.append(
            dict(
                r,
                perfil=f"combo_{d}_{c}_{o}",
                speedup_e2e=round(baseline_e2e["latencia_ms"]["media"] / r["latencia_ms"]["media"], 2),
            )
        )

    return {
        "data": time.strftime("%Y-%m-%d %H:%M:%S"),
        "duracao_estudo_s": round(time.perf_counter() - t0_estudo, 2),
        "parametros": {"diretorio_imagens": str(diretorio_imagens), "device": device, "total_imagens": len(imagens)},
        "geometria_crops_det640": geometria,
        "baseline_e2e": baseline_e2e,
        "sweep_classificacao": sweep_cls,
        "sweep_ocr": sweep_ocr,
        "sweep_deteccao": sweep_det,
        "combinacoes_e2e": combinacoes_e2e,
    }


def salvar_resultados_resolucoes(
    dados: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, Path]:
    """
    Converte o dicionário de resultados de C4-01 em 5 arquivos CSV padronizados
    + `metadados.json`.
    """
    pasta = Path(output_dir)
    metadados = montar_metadados_experimento(
        experimento_id=EXPERIMENTO_ID,
        script_origem="Benchmark/experimentos/avaliar_resolucoes.py",
        objetivo=OBJETIVO,
        justificativa=JUSTIFICATIVA_CIENTIFICA,
        metodologia=METODOLOGIA,
        duracao_execucao_s=float(dados.get("duracao_estudo_s", 0.0)),
        parametros=dados.get("parametros", {"formato": "pt", "device": "cpu", "total_imagens": 172}),
        origem_dados={
            "placas_detectadas_det640": dados.get("geometria_crops_det640", {}).get("placas_detectadas_det640"),
            "submetidas_upscale_pct": dados.get("geometria_crops_det640", {}).get("submetidas_upscale_pct"),
            "etapas_avaliadas": ["classificacao", "ocr", "deteccao", "combinacoes_e2e"],
        },
        data_hora_sobrescrita=dados.get("data"),
    )

    geo = dados.get("geometria_crops_det640", {})
    linhas_geo = []
    for metrica_chave in (
        "area_placa_sobre_imagem_pct",
        "crop_cru_largura_px",
        "crop_cru_altura_px",
        "crop_proc_largura_px",
        "crop_proc_altura_px",
    ):
        if metrica_chave in geo:
            linha = dict(geo[metrica_chave])
            linha.update({
                "metrica": metrica_chave,
                "placas_detectadas": geo.get("placas_detectadas_det640", ""),
                "submetidas_upscale": geo.get("submetidas_upscale_melhorias", ""),
                "submetidas_upscale_pct": geo.get("submetidas_upscale_pct", ""),
            })
            linhas_geo.append(linha)

    linhas_cls = [
        {
            "imgsz": item["imgsz"],
            "cls_ok": item["cls_ok"],
            "cls_total": item["cls_total"],
            "cls_pct": item["cls_pct"],
            "erros_mercosul_para_antigo": item["erros_mercosul_para_antigo"],
            "erros_antigo_para_mercosul": item["erros_antigo_para_mercosul"],
            "conf_media": item["conf_media"],
            "latencia_media_ms": item["latencia_ms"]["media"],
            "latencia_p50_ms": item["latencia_ms"]["mediana"],
            "latencia_p95_ms": item["latencia_ms"]["p95"],
            "speedup_etapa": item["speedup_etapa"],
            "flops_relativos": item["flops_relativos"],
        }
        for item in dados.get("sweep_classificacao", [])
    ]

    linhas_ocr = [
        {
            "imgsz": item["imgsz"],
            "ocr_ok": item["ocr_ok"],
            "ocr_pct_172": item["ocr_pct_172"],
            "mercosul_ok": item["mercosul_ok"],
            "mercosul_pct": item["mercosul_pct"],
            "antigo_ok": item["antigo_ok"],
            "antigo_pct": item["antigo_pct"],
            "validas_regex": item["validas_regex"],
            "regex_pct": item["regex_pct"],
            "conf_media": item["conf_media"],
            "latencia_media_ms": item["latencia_ms"]["media"],
            "latencia_p50_ms": item["latencia_ms"]["mediana"],
            "latencia_p95_ms": item["latencia_ms"]["p95"],
            "speedup_etapa": item["speedup_etapa"],
            "flops_relativos": item["flops_relativos"],
        }
        for item in dados.get("sweep_ocr", [])
    ]

    linhas_det = [
        {
            "imgsz": item["imgsz"],
            "det_ok": item["det_ok"],
            "det_pct": item["det_pct"],
            "erros_det": item["erros_det"],
            "fora_carro": item["fora_carro"],
            "cls_ok": item["cls_ok"],
            "cls_total": item["cls_total"],
            "cls_pct": item["cls_pct"],
            "ocr_ok": item["ocr_ok"],
            "ocr_pct": item["ocr_pct"],
            "mercosul_ok": item["mercosul_ok"],
            "mercosul_pct": item["mercosul_pct"],
            "antigo_ok": item["antigo_ok"],
            "antigo_pct": item["antigo_pct"],
            "latencia_etapa_det_media_ms": item["latencia_etapa_det_ms"]["media"],
            "latencia_etapa_det_p95_ms": item["latencia_etapa_det_ms"]["p95"],
            "latencia_e2e_media_ms": item["latencia_ms"]["media"],
            "latencia_e2e_p50_ms": item["latencia_ms"]["mediana"],
            "latencia_e2e_p95_ms": item["latencia_ms"]["p95"],
            "fps": item["fps"],
            "speedup_etapa_det": item["speedup_etapa_det"],
            "speedup_e2e": item["speedup_e2e"],
            "flops_relativos": item["flops_relativos"],
        }
        for item in dados.get("sweep_deteccao", [])
    ]

    linhas_e2e = [
        {
            "perfil": item["perfil"],
            "imgsz_det": item["config"]["det"],
            "imgsz_cls": item["config"]["cls"],
            "imgsz_ocr": item["config"]["ocr"],
            "det_ok": item["det_ok"],
            "det_pct": item["det_pct"],
            "cls_ok": item["cls_ok"],
            "cls_total": item["cls_total"],
            "cls_pct": item["cls_pct"],
            "validas_regex": item["validas_regex"],
            "regex_pct": item["regex_pct"],
            "ocr_ok": item["ocr_ok"],
            "ocr_pct": item["ocr_pct"],
            "mercosul_ok": item["mercosul_ok"],
            "mercosul_pct": item["mercosul_pct"],
            "antigo_ok": item["antigo_ok"],
            "antigo_pct": item["antigo_pct"],
            "tempo_total_s": item["tempo_total_s"],
            "latencia_media_ms": item["latencia_ms"]["media"],
            "latencia_p50_ms": item["latencia_ms"]["mediana"],
            "latencia_p95_ms": item["latencia_ms"]["p95"],
            "fps": item["fps"],
            "speedup_e2e": item["speedup_e2e"],
        }
        for item in dados.get("combinacoes_e2e", [])
    ]

    return {
        "geometria_csv": salvar_csv_experimento(
            anexar_colunas_metadados_csv(linhas_geo, metadados),
            COLUNAS_GEOMETRIA,
            pasta / "geometria_crops.csv",
        ),
        "cls_csv": salvar_csv_experimento(
            anexar_colunas_metadados_csv(linhas_cls, metadados),
            COLUNAS_CLS,
            pasta / "sweep_classificacao.csv",
        ),
        "ocr_csv": salvar_csv_experimento(
            anexar_colunas_metadados_csv(linhas_ocr, metadados),
            COLUNAS_OCR,
            pasta / "sweep_ocr.csv",
        ),
        "det_csv": salvar_csv_experimento(
            anexar_colunas_metadados_csv(linhas_det, metadados),
            COLUNAS_DET,
            pasta / "sweep_deteccao.csv",
        ),
        "e2e_csv": salvar_csv_experimento(
            anexar_colunas_metadados_csv(linhas_e2e, metadados),
            COLUNAS_E2E,
            pasta / "combinacoes_e2e.csv",
        ),
        "metadados_json": salvar_metadados_json(metadados, pasta / "metadados.json"),
    }


def criar_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark isolado de resoluções `imgsz` por etapa do ANPRPipeline (C4-01)."
    )
    parser.add_argument("--diretorio", default="Dataset/Test", help="Diretório das imagens de teste.")
    parser.add_argument("--rotulos", default="./Dataset/dataset_rotulos.json", help="Caminho do JSON de rótulos.")
    parser.add_argument("--device", default="cpu", help="Dispositivo YOLO (padrão: cpu).")
    parser.add_argument("--limite", type=int, default=None, help="Limita quantidade de imagens.")
    parser.add_argument(
        "--output-dir",
        default="Benchmark/resultados_experimentos/c4_01_resolucoes",
        help="Diretório de saída padronizado (CSVs + metadados.json).",
    )
    parser.add_argument(
        "--converter-json",
        default=None,
        help="Converte um JSON já coletado de C4-01 para CSVs + metadados.json sem reexecutar inferência.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Valida parâmetros e exibe o plano sem rodar YOLO.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = criar_parser()
    args = parser.parse_args(argv)

    if args.dry_run:
        print(f"[DRY-RUN] Experimento {EXPERIMENTO_ID} -> {args.output_dir}")
        print(f"  Objetivo: {OBJETIVO}")
        print("  Sweeps: cls=[320,224,160,128] | ocr=[640,512,416,320,256] | det=[640,512,416,320] + 5 combos E2E")
        return 0

    if args.converter_json:
        dados = json.loads(Path(args.converter_json).read_text(encoding="utf-8"))
        dados.setdefault(
            "parametros",
            {
                "diretorio_imagens": str(args.diretorio),
                "device": args.device,
                "formato": "pt",
                "origem_conversao": str(args.converter_json),
            },
        )
        saidas = salvar_resultados_resolucoes(dados, args.output_dir)
        print(f"[RESOLUÇÕES] Convertido em {args.output_dir}: {len(saidas)} arquivos gerados.")
        return 0

    dados = executar_estudo_completo(
        diretorio_imagens=args.diretorio,
        caminho_rotulos=args.rotulos,
        device=args.device,
        limite=args.limite,
    )
    saidas = salvar_resultados_resolucoes(dados, args.output_dir)
    print(f"[RESOLUÇÕES] Estudo salvo em {args.output_dir} ({len(saidas)} arquivos) em {dados['duracao_estudo_s']}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
