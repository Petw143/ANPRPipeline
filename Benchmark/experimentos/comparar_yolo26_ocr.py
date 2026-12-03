"""
Benchmark comparativo controlado do pipeline ANPR contra YOLO26-OCR (C5-03).

Compara nas mesmas 172 imagens de ``Dataset/Test/``:
1. ``baseline_m_n_m_m``: pipeline multi-estágio padrão (YOLO ``M-N-M-M``, cls YOLO).
2. ``otimizado_n_n_n_n_hsv``: pipeline embarcado otimizado (YOLO ``N-N-N-N``, cls HSV + fallback, ``imgsz_cls=224``).
3. ``yolo26_ocr_puro_full``: Ultralytics ``solutions.OCR`` (``yolo26*-text.pt`` + ``PP-OCRv6``) na imagem inteira.
4. ``yolo26_ocr_puro_crop``: detector ``N`` + crop/pré-processamento do pipeline + ``solutions.OCR`` no crop da placa.
5. ``yolo26_ocr_ft_full`` / ``yolo26_ocr_ft_crop``: braços opcionais usando ``--modelo-yolo26-ocr-ft`` após fine-tuning no Colab.
"""

from __future__ import annotations

import argparse
import gc
import math
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

PROJETO_RAIZ = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = PROJETO_RAIZ / "Benchmark"
for caminho_sys in (PROJETO_RAIZ, BENCHMARK_DIR):
    if str(caminho_sys) not in sys.path:
        sys.path.insert(0, str(caminho_sys))

import cv2
import numpy as np

import pipeline
from Benchmark.core import _calcular_percentil
from Benchmark.experimentos.avaliar_pareto import listar_imagens_avaliacao, resolver_caminhos_preset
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
from Functions.corrigir_perspectiva import corrigir_perspectiva_placa
from Functions.melhorar_qualidade_placa import aplicar_melhorias_condicionais
from Functions.validar_placa_mercosul import corrigir_placa, validar_placa
from main import (
    carregar_rotulos,
    comparar_placa_com_rotulo,
)
from pipeline import PlacaForaDoCarroException

EXPERIMENTO_ID = "c5_03_yolo26_ocr"
OBJETIVO = (
    "Comparar de forma controlada o pipeline ANPR multi-estágio (baseline M-N-M-M e versão "
    "embarcada otimizada N-N-N-N + HSV) contra o Ultralytics YOLO26-OCR (yolo26n-text.pt + "
    "PP-OCRv6) em imagem inteira, em crop assistido por detecção e em variante fine-tuned."
)
JUSTIFICATIVA_CIENTIFICA = (
    "O YOLO26-OCR (solutions.OCR) é um pipeline genérico de scene-text (detector YOLO26-OBB "
    "de texto + reconhecedor PP-OCRv6 em ONNX Runtime/TensorRT). Avaliá-lo no mesmo protocolo "
    "estatístico nas 172 imagens quantifica o ganho real da arquitetura especializada (crop + "
    "classificação HSV + OCR dedicado + validação/correção por Regex) em exact match, CER, "
    "latência, memória e portabilidade para embarcados."
)
METODOLOGIA = (
    "Avaliação controlada nas 172 imagens de Dataset/Test/ (rotuladas em Dataset/dataset_rotulos.json) "
    "com warmup prévio na primeira imagem fora da cronometragem, modo_embarcado=True (zero I/O "
    "em disco), limpeza de cache entre braços, telemetria de RAM/VRAM/disco e medição pareada "
    "de exact match (bruto e pós-Regex), CER, acurácia posicional e Mercosul vs. Antigo."
)

RUIDOS_INSTITUCIONAIS_PLACA = frozenset({"BRASIL", "MERCOSUL", "MERCOSUR", "BR"})

MODELO_FT_CROP_PADRAO = Path("Models/YOLO26_OCR/yolo26_text_ft_best.pt")
MODELO_FT_FULL_PADRAO = Path("Models/YOLO26_OCR/yolo26_text_ft_best_veiculo_placa_inteira.pt")

BRACOS_PADRAO = [
    "baseline_m_n_m_m",
    "otimizado_n_n_n_n_hsv",
    "yolo26_ocr_puro_full",
    "yolo26_ocr_puro_crop",
]

COLUNAS_RESUMO = [
    "braco",
    "descricao",
    "total_imagens",
    "det_ok",
    "det_pct",
    "erros_det",
    "fora_carro",
    "erros_gerais",
    "ocr_bruto_ok",
    "ocr_bruto_pct",
    "ocr_ok",
    "ocr_pct",
    "passou_somente_por_regex",
    "validas_regex",
    "regex_pct",
    "cer_medio_global",
    "cer_medio_detectadas",
    "acuracia_posicional_media",
    "mercosul_ok",
    "mercosul_total",
    "mercosul_pct",
    "antigo_ok",
    "antigo_total",
    "antigo_pct",
    "tempo_total_s",
    "latencia_media_ms",
    "latencia_std_ms",
    "latencia_p50_ms",
    "latencia_p95_ms",
    "latencia_p99_ms",
    "latencia_ocr_isolada_ms",
    "fps",
    "tamanho_modelos_mb",
    "ram_rss_mb",
    "ram_pico_mb",
    "vram_pico_mb",
    "temp_media_c",
    "temp_max_c",
    "backend_ocr",
]
COLUNAS_RESUMO_CSV = COLUNAS_RESUMO + COLUNAS_METADADOS_CSV

COLUNAS_POR_IMAGEM = [
    "braco",
    "imagem",
    "modelo_esperado",
    "placa_esperada",
    "detectada",
    "erro_etapa",
    "placa_bruta",
    "placa_final",
    "passou_somente_por_regex",
    "acertou_bruto",
    "acertou_final",
    "cer_bruto",
    "cer_final",
    "acuracia_posicional",
    "confianca_ocr",
    "latencia_ms",
    "latencia_ocr_isolada_ms",
    "tokens_detectados",
]


def normalizar_texto_ocr(texto: str) -> str:
    """Normaliza saída textual de OCR removendo separadores e mantendo A-Z/0-9."""
    return re.sub(r"[^A-Z0-9]", "", str(texto or "").upper())


def distancia_levenshtein(a: str, b: str) -> int:
    """Calcula distância de edição de Levenshtein entre duas strings."""
    s1 = str(a or "")
    s2 = str(b or "")
    if len(s1) < len(s2):
        s1, s2 = s2, s1
    if not s2:
        return len(s1)

    anterior = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1, start=1):
        atual = [i]
        for j, c2 in enumerate(s2, start=1):
            custo_sub = 0 if c1 == c2 else 1
            atual.append(min(atual[j - 1] + 1, anterior[j] + 1, anterior[j - 1] + custo_sub))
        anterior = atual
    return anterior[-1]


def extrair_placas_referencia(referencia: Any) -> list[str]:
    """
    Extrai uma lista normalizada de placas de referência a partir de ``str``,
    ``list``/``tuple`` ou dicionário ``{"placa": ...}`` (cenas com múltiplas placas).
    """
    if isinstance(referencia, dict):
        valor = referencia.get("placa", "")
    else:
        valor = referencia

    if isinstance(valor, (list, tuple)):
        brutos = valor
    elif valor is None:
        brutos = []
    else:
        brutos = [valor]

    placas: list[str] = []
    for item in brutos:
        norm = normalizar_texto_ocr(item)
        if norm:
            placas.append(norm)
    return placas


def _formatar_placas_referencia(rotulo: dict[str, Any]) -> str:
    """Formata referência única ou multi-placa para gravação legível em CSV."""
    placas = extrair_placas_referencia(rotulo)
    return "|".join(placas)


def _formatar_modelo_referencia(rotulo: dict[str, Any]) -> str:
    """Preserva modelo unitário ('mercosul'/'antigo') e serializa listas com '|'."""
    modelo = rotulo.get("modelo")
    if isinstance(modelo, (list, tuple)):
        return "|".join(str(m).strip().lower() for m in modelo if str(m).strip())
    return str(modelo or "").strip().lower()


def calcular_cer(predicao: str, referencia: Any) -> float:
    """
    Calcula Character Error Rate (Levenshtein / comprimento da referência).
    Quando há múltiplas placas válidas na cena, retorna o menor CER entre elas.
    """
    pred = normalizar_texto_ocr(predicao)
    if isinstance(referencia, (dict, list, tuple)):
        refs = extrair_placas_referencia(referencia)
        if not refs:
            return 0.0 if not pred else 1.0
        return min(calcular_cer(pred, ref) for ref in refs)

    ref = normalizar_texto_ocr(referencia)
    if not ref:
        return 0.0 if not pred else 1.0
    return round(distancia_levenshtein(pred, ref) / float(len(ref)), 4)


def calcular_acuracia_posicional(predicao: str, referencia: Any) -> float:
    """
    Calcula fração de posições exatas idênticas em relação à placa esperada.
    Quando há múltiplas placas válidas na cena, retorna a maior acurácia posicional.
    """
    pred = normalizar_texto_ocr(predicao)
    if isinstance(referencia, (dict, list, tuple)):
        refs = extrair_placas_referencia(referencia)
        if not refs:
            return 1.0 if not pred else 0.0
        return max(calcular_acuracia_posicional(pred, ref) for ref in refs)

    ref = normalizar_texto_ocr(referencia)
    if not ref:
        return 1.0 if not pred else 0.0
    acertos = sum(1 for ch_p, ch_r in zip(pred, ref) if ch_p == ch_r)
    return round(acertos / float(len(ref)), 4)


def decodificar_ctc_logits(
    probs: np.ndarray,
    caracteres: Sequence[str],
) -> list[tuple[str, float]]:
    """
    Decodifica logits CTC no mesmo padrão de ``ultralytics.solutions.ocr.TextRecognizer``.
    """
    ids = probs.argmax(-1)
    scores = probs.max(-1)
    saida: list[tuple[str, float]] = []
    for seq_scores, seq_ids in zip(scores, ids):
        keep = (seq_ids != 0) & np.r_[True, seq_ids[1:] != seq_ids[:-1]]
        texto = "".join(caracteres[int(c)] for c in seq_ids[keep])
        conf = float(seq_scores[keep].mean()) if keep.any() else 0.0
        saida.append((texto, conf))
    return saida


class ReconhecedorPPOCRv6Compativel:
    """
    Wrapper compatível com Python 3.10 + ONNX Runtime < 1.26 para o peso oficial
    ``PP-OCRv6_medium_rec.onnx`` da Ultralytics (sem depender de ``torch.from_dlpack``).
    """

    def __init__(
        self,
        modelo_onnx: str | Path,
        device: str | None = None,
    ) -> None:
        import onnxruntime as ort

        self.modelo_path = Path(modelo_onnx)
        if not self.modelo_path.is_file():
            raise FileNotFoundError(f"Reconhecedor ONNX não encontrado: {self.modelo_path}")

        providers = ["CPUExecutionProvider"]
        if device is not None and str(device).strip().lower() not in {"cpu", "none"}:
            disponiveis = ort.get_available_providers()
            if "CUDAExecutionProvider" in disponiveis:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        self.session = ort.InferenceSession(str(self.modelo_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        meta = self.session.get_modelmeta().custom_metadata_map
        alfabeto = meta.get("character", "")
        if not alfabeto:
            raise ValueError(f"Metadado 'character' ausente em {self.modelo_path}")
        self.caracteres = ["", *alfabeto.split("\n"), " "]

    def reconhecer_lote(self, crops: list[np.ndarray], batch: int = 8) -> list[tuple[str, float]]:
        """Executa pré-processamento, batching por largura e decodificação CTC fiel ao TextRecognizer."""
        if not crops:
            return []

        linhas: list[np.ndarray] = []
        for crop in crops:
            if crop.shape[0] >= 1.5 * crop.shape[1]:
                crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
            largura = min(3200, max(1, round(48 * crop.shape[1] / max(crop.shape[0], 1))))
            redimensionado = cv2.resize(crop, (largura, 48)).transpose(2, 0, 1) / 127.5 - 1.0
            linhas.append(redimensionado)

        ordem = sorted(range(len(linhas)), key=lambda idx: linhas[idx].shape[2])
        leituras: list[tuple[str, float]] = [("", 0.0)] * len(linhas)

        for inicio in range(0, len(ordem), batch):
            indices = ordem[inicio : inicio + batch]
            largura_lote = max(320, linhas[indices[-1]].shape[2])
            tensor_x = np.zeros((len(indices), 3, 48, largura_lote), dtype=np.float32)
            for j, idx in enumerate(indices):
                w_item = linhas[idx].shape[2]
                tensor_x[j, :, :, :w_item] = linhas[idx]
            probs = self.session.run(None, {self.input_name: tensor_x})[0]
            decodificados = decodificar_ctc_logits(probs, self.caracteres)
            for idx, leitura in zip(indices, decodificados):
                leituras[idx] = leitura

        return leituras

    def __call__(self, crop: np.ndarray) -> tuple[str, float]:
        return self.reconhecer_lote([crop])[0]


def extrair_candidato_placa_ocr(registros_texto: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """
    Seleciona o melhor candidato de placa brasileira entre os registros retornados por
    ``solutions.OCR`` (``result.texts``), filtrando ruídos institucionais e agrupando
    palavras da mesma linha quando necessário (ex.: placas de duas linhas).
    """
    tokens_validos: list[dict[str, Any]] = []
    tokens_brutos_log: list[str] = []

    for item in registros_texto or []:
        bruto = str(item.get("text", "")).strip()
        norm = normalizar_texto_ocr(bruto)
        conf_rec = float(item.get("confidence", 0.0) or 0.0)
        conf_det = float(item.get("detection_confidence", conf_rec) or 0.0)
        linha = int(item.get("line", 0) or 0)
        if not norm:
            continue
        tokens_brutos_log.append(f"{norm}({conf_rec:.2f})")
        tokens_validos.append(
            {
                "texto": norm,
                "confianca": conf_rec,
                "conf_det": conf_det,
                "linha": linha,
            }
        )

    if not tokens_validos:
        return {
            "placa_bruta": "",
            "placa_corrigida": "",
            "valida_bruta": False,
            "valida_corrigida": False,
            "passou_somente_por_regex": False,
            "confianca_media": 0.0,
            "tokens_detectados": [],
        }

    nao_ruidos = [t for t in tokens_validos if t["texto"] not in RUIDOS_INSTITUCIONAIS_PLACA]
    base_tokens = nao_ruidos if nao_ruidos else tokens_validos

    candidatos_mapa: dict[str, dict[str, Any]] = {}

    def _registrar_candidato(texto: str, conf: float) -> None:
        if not texto:
            return
        existente = candidatos_mapa.get(texto)
        if existente is None or conf > existente["confianca"]:
            candidatos_mapa[texto] = {"texto": texto, "confianca": float(conf)}

    for tok in base_tokens:
        _registrar_candidato(tok["texto"], tok["confianca"])

    por_linha: dict[int, list[dict[str, Any]]] = {}
    for tok in base_tokens:
        por_linha.setdefault(tok["linha"], []).append(tok)

    for itens_linha in por_linha.values():
        if len(itens_linha) > 1:
            concat = "".join(t["texto"] for t in itens_linha)
            conf_m = sum(t["confianca"] for t in itens_linha) / len(itens_linha)
            _registrar_candidato(concat, conf_m)

    if len(por_linha) >= 2:
        linhas_ordenadas = [por_linha[k] for k in sorted(por_linha)]
        for i in range(len(linhas_ordenadas) - 1):
            combinado = linhas_ordenadas[i] + linhas_ordenadas[i + 1]
            concat = "".join(t["texto"] for t in combinado)
            if 5 <= len(concat) <= 9:
                conf_m = sum(t["confianca"] for t in combinado) / len(combinado)
                _registrar_candidato(concat, conf_m)

    avaliados: list[dict[str, Any]] = []
    for cand in candidatos_mapa.values():
        bruto = cand["texto"]
        valida_bruta = validar_placa(bruto, padrao="ambos") is not False
        if valida_bruta:
            # Preserva placas Antigo já válidas (evita que corrigir_placa("ambos") tente Mercosul antes).
            corrigida = bruto
            valida_corr = True
        else:
            corrigida_ret = corrigir_placa(bruto, padrao="ambos")
            valida_corr = corrigida_ret is not False
            corrigida = str(corrigida_ret) if valida_corr else bruto
        avaliados.append(
            {
                "placa_bruta": bruto,
                "placa_corrigida": corrigida,
                "valida_bruta": valida_bruta,
                "valida_corrigida": valida_corr,
                "passou_somente_por_regex": bool((not valida_bruta) and valida_corr),
                "confianca_media": round(cand["confianca"], 4),
            }
        )

    escolhido = max(
        avaliados,
        key=lambda item: (
            1 if item["valida_bruta"] else 0,
            1 if item["valida_corrigida"] else 0,
            1 if len(item["placa_corrigida"]) == 7 else 0,
            -abs(len(item["placa_corrigida"]) - 7),
            item["confianca_media"],
        ),
    )
    escolhido["tokens_detectados"] = tokens_brutos_log
    return escolhido


def tabela_compatibilidade_exportacao() -> list[dict[str, str]]:
    """Consolida matriz factual de portabilidade e restrições de exportação embarcada."""
    return [
        {
            "arquitetura": "Pipeline Especializado (M-N-M-M / N-N-N-N)",
            "tensorrt_jetson": "Nativo (.engine FP16/INT8 em todos os 3-4 estágios YOLO26)",
            "onnx_cpu_gpu": "Nativo (.onnx FP32/INT8 seletivo em ONNX Runtime CPU/CUDA)",
            "ncnn_rpi5": "Nativo (_ncnn_model ARM NEON em todos os estágios YOLO26)",
            "requisitos_runtime": "Python 3.10+, Ultralytics >= 8.4, ONNX Runtime / TensorRT / NCNN",
            "observacoes": "Com --modo hsv elimina inferência de rede na Etapa 2 (68-85% direto).",
        },
        {
            "arquitetura": "YOLO26-OCR (solutions.OCR: yolo26*-text.pt + PP-OCRv6)",
            "tensorrt_jetson": "Parcial/Condicional (detector OBB .engine + reconhecedor FP16 via onnxconverter-common)",
            "onnx_cpu_gpu": "Nativo no reconhecedor (PP-OCRv6_medium_rec.onnx) + detector OBB exportável para .onnx",
            "ncnn_rpi5": "Não suportado end-to-end nativamente (TextRecognizer aceita apenas ONNX Runtime ou TensorRT)",
            "requisitos_runtime": "TextRecognizer nativo exige Python >= 3.11 e onnxruntime >= 1.26.0 (DLPack); Python 3.10 requer callable ORT.",
            "observacoes": "Restrição crítica em Jetson com Ubuntu 22.04 (Python 3.10 padrão).",
        },
    ]


def _suporta_text_recognizer_nativo() -> bool:
    """Verifica se o ambiente atende Python >= 3.11 e onnxruntime >= 1.26.0."""
    if sys.version_info < (3, 11):
        return False
    try:
        import onnxruntime as ort

        partes = [int(x) for x in str(ort.__version__).split(".")[:2]]
        return tuple(partes) >= (1, 26)
    except Exception:
        return False


def criar_solucao_yolo26_ocr(
    modelo_det_path: str | Path,
    modelo_rec_path: str | Path,
    imgsz: int = 640,
    device: str | None = "cpu",
    conf: float = 0.25,
) -> tuple[Any, str]:
    """
    Instancia ``ultralytics.solutions.OCR`` usando reconhecedor nativo quando disponível
    ou ``ReconhecedorPPOCRv6Compativel`` em Python 3.10 / ONNX Runtime < 1.26.
    """
    from ultralytics import solutions

    kwargs: dict[str, Any] = {
        "model": str(modelo_det_path),
        "imgsz": int(imgsz),
        "conf": float(conf),
        "verbose": False,
        "show": False,
    }
    if device is not None:
        kwargs["device"] = device

    if _suporta_text_recognizer_nativo():
        kwargs["recognizer"] = "paddleocr"
        ocr = solutions.OCR(**kwargs)
        return ocr, "ultralytics_TextRecognizer_nativo"

    reconhecedor = ReconhecedorPPOCRv6Compativel(modelo_rec_path, device=device)
    kwargs["recognizer"] = reconhecedor
    ocr = solutions.OCR(**kwargs)
    ocr.recognize = reconhecedor.reconhecer_lote
    return ocr, "PP-OCRv6_ONNX_Python310_compat"


def _resumir_latencias(tempos_ms: list[float]) -> dict[str, float]:
    """Calcula estatísticas de latência alinhadas ao ``Benchmark/core.py``."""
    if not tempos_ms:
        return {
            "media": 0.0,
            "std": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "fps": 0.0,
        }
    ordenados = sorted(tempos_ms)
    media = statistics.mean(ordenados)
    std = statistics.stdev(ordenados) if len(ordenados) > 1 else 0.0
    return {
        "media": round(media, 2),
        "std": round(std, 2),
        "p50": round(_calcular_percentil(ordenados, 50.0), 2),
        "p95": round(_calcular_percentil(ordenados, 95.0), 2),
        "p99": round(_calcular_percentil(ordenados, 99.0), 2),
        "fps": round(1000.0 / media, 2) if media > 0 else 0.0,
    }


def _consolidar_resumo_braco(
    braco: str,
    descricao: str,
    registros_imagem: list[dict[str, Any]],
    rotulos: dict[str, Any],
    imagens: list[Path],
    tempos_ms: list[float],
    tempos_ocr_isolados_ms: list[float],
    erros_det: int,
    fora_carro: int,
    erros_gerais: int,
    validas_regex: int,
    passou_somente_por_regex: int,
    tempo_total_s: float,
    tamanho_modelos_mb: float,
    mem_depois: dict[str, Any],
    telemetria_resumo: dict[str, Any],
    backend_ocr: str,
) -> dict[str, Any]:
    """Consolida métricas de acurácia, erro por caractere, latência e hardware de um braço."""
    total_imagens = len(imagens)
    det_ok = sum(1 for r in registros_imagem if r["detectada"])
    ocr_bruto_ok = sum(1 for r in registros_imagem if r["acertou_bruto"])
    ocr_ok = sum(1 for r in registros_imagem if r["acertou_final"])

    total_mercosul = sum(
        1 for p in imagens
        if isinstance(rotulos.get(p.name), dict) and rotulos[p.name].get("modelo") == "mercosul"
    )
    total_antigo = sum(
        1 for p in imagens
        if isinstance(rotulos.get(p.name), dict) and rotulos[p.name].get("modelo") == "antigo"
    )
    mercosul_ok = sum(
        1 for r in registros_imagem if r["modelo_esperado"] == "mercosul" and r["acertou_final"]
    )
    antigo_ok = sum(
        1 for r in registros_imagem if r["modelo_esperado"] == "antigo" and r["acertou_final"]
    )

    cers_globais = [float(r["cer_final"]) for r in registros_imagem if r["placa_esperada"]]
    cers_detectadas = [
        float(r["cer_final"]) for r in registros_imagem if r["detectada"] and r["placa_esperada"]
    ]
    accs_pos = [float(r["acuracia_posicional"]) for r in registros_imagem if r["placa_esperada"]]

    stats_lat = _resumir_latencias(tempos_ms)
    ocr_isolada = (
        round(statistics.mean(tempos_ocr_isolados_ms), 2)
        if tempos_ocr_isolados_ms
        else stats_lat["media"]
    )

    return {
        "braco": braco,
        "descricao": descricao,
        "total_imagens": total_imagens,
        "det_ok": det_ok,
        "det_pct": round((det_ok / total_imagens) * 100.0, 2) if total_imagens else 0.0,
        "erros_det": erros_det,
        "fora_carro": fora_carro,
        "erros_gerais": erros_gerais,
        "ocr_bruto_ok": ocr_bruto_ok,
        "ocr_bruto_pct": round((ocr_bruto_ok / total_imagens) * 100.0, 2) if total_imagens else 0.0,
        "ocr_ok": ocr_ok,
        "ocr_pct": round((ocr_ok / total_imagens) * 100.0, 2) if total_imagens else 0.0,
        "passou_somente_por_regex": passou_somente_por_regex,
        "validas_regex": validas_regex,
        "regex_pct": round((validas_regex / det_ok) * 100.0, 2) if det_ok else 0.0,
        "cer_medio_global": round(statistics.mean(cers_globais), 4) if cers_globais else 0.0,
        "cer_medio_detectadas": round(statistics.mean(cers_detectadas), 4) if cers_detectadas else 0.0,
        "acuracia_posicional_media": round(statistics.mean(accs_pos), 4) if accs_pos else 0.0,
        "mercosul_ok": mercosul_ok,
        "mercosul_total": total_mercosul,
        "mercosul_pct": round((mercosul_ok / total_mercosul) * 100.0, 2) if total_mercosul else 0.0,
        "antigo_ok": antigo_ok,
        "antigo_total": total_antigo,
        "antigo_pct": round((antigo_ok / total_antigo) * 100.0, 2) if total_antigo else 0.0,
        "tempo_total_s": round(tempo_total_s, 2),
        "latencia_media_ms": stats_lat["media"],
        "latencia_std_ms": stats_lat["std"],
        "latencia_p50_ms": stats_lat["p50"],
        "latencia_p95_ms": stats_lat["p95"],
        "latencia_p99_ms": stats_lat["p99"],
        "latencia_ocr_isolada_ms": ocr_isolada,
        "fps": stats_lat["fps"],
        "tamanho_modelos_mb": tamanho_modelos_mb,
        "ram_rss_mb": mem_depois.get("ram_rss_mb"),
        "ram_pico_mb": mem_depois.get("ram_pico_mb"),
        "vram_pico_mb": mem_depois.get("vram_pico_mb"),
        "temp_media_c": telemetria_resumo.get("temp_media_c"),
        "temp_max_c": telemetria_resumo.get("temp_max_c"),
        "backend_ocr": backend_ocr,
    }


def avaliar_braco_pipeline(
    braco: str,
    descricao: str,
    preset: str,
    usar_hsv: bool,
    imgsz_cls: int,
    imagens: list[Path],
    rotulos: dict[str, Any],
    device: str = "cpu",
    telemetria_backend: str = "off",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Executa um braço baseado no pipeline modular ANPRPipeline."""
    caminhos = resolver_caminhos_preset(preset, models_root="Models/V26", formato="pt")
    tamanho_mb = calcular_tamanho_em_disco_mb(caminhos.values())

    if imagens:
        try:
            pipeline.processar_placa(
                str(imagens[0]),
                modelo_deteccao_path=caminhos["detection"],
                modelo_classificacao_path=caminhos["classification"],
                modelo_piv_path=caminhos["mercosur"],
                modelo_renavam_path=caminhos["renavam"],
                usar_classificacao_cor=usar_hsv,
                modo_embarcado=True,
                device=device,
                imgsz_deteccao=640,
                imgsz_classificacao=imgsz_cls,
                imgsz_ocr=640,
            )
        except Exception:
            pass

    resetar_pico_vram()
    coletor = ColetorTelemetriaHardware(backend=telemetria_backend, intervalo_s=1.0)
    coletor.iniciar()

    registros_imagem: list[dict[str, Any]] = []
    tempos_ms: list[float] = []
    erros_det = 0
    fora_carro = 0
    erros_gerais = 0
    validas_regex = 0
    passou_regex = 0

    t_inicio = time.perf_counter()
    try:
        for p in imagens:
            rotulo = rotulos.get(p.name) or {}
            placa_esperada = _formatar_placas_referencia(rotulo)
            modelo_esperado = _formatar_modelo_referencia(rotulo)
            t0 = time.perf_counter()
            try:
                res = pipeline.processar_placa(
                    str(p),
                    modelo_deteccao_path=caminhos["detection"],
                    modelo_classificacao_path=caminhos["classification"],
                    modelo_piv_path=caminhos["mercosur"],
                    modelo_renavam_path=caminhos["renavam"],
                    usar_classificacao_cor=usar_hsv,
                    modo_embarcado=True,
                    device=device,
                    imgsz_deteccao=640,
                    imgsz_classificacao=imgsz_cls,
                    imgsz_ocr=640,
                )
                lat_ms = (time.perf_counter() - t0) * 1000.0
                tempos_ms.append(lat_ms)

                placa_bruta = normalizar_texto_ocr(res.get("placa_bruta", ""))
                placa_final = normalizar_texto_ocr(res.get("placa", ""))
                valida = bool(res.get("valida", False))
                if valida:
                    validas_regex += 1

                acertou_bruto = comparar_placa_com_rotulo(placa_bruta, rotulo)
                acertou_final = comparar_placa_com_rotulo(placa_final, rotulo)
                somente_regex = (not acertou_bruto) and acertou_final
                if somente_regex:
                    passou_regex += 1

                registros_imagem.append(
                    {
                        "braco": braco,
                        "imagem": p.name,
                        "modelo_esperado": modelo_esperado,
                        "placa_esperada": placa_esperada,
                        "detectada": True,
                        "erro_etapa": "",
                        "placa_bruta": placa_bruta,
                        "placa_final": placa_final,
                        "passou_somente_por_regex": somente_regex,
                        "acertou_bruto": acertou_bruto,
                        "acertou_final": acertou_final,
                        "cer_bruto": calcular_cer(placa_bruta, rotulo),
                        "cer_final": calcular_cer(placa_final, rotulo),
                        "acuracia_posicional": calcular_acuracia_posicional(placa_final, rotulo),
                        "confianca_ocr": float(res.get("confianca", {}).get("caracteres_media", 0.0)),
                        "latencia_ms": round(lat_ms, 2),
                        "latencia_ocr_isolada_ms": round(lat_ms, 2),
                        "tokens_detectados": "",
                    }
                )
            except ValueError as exc:
                lat_ms = (time.perf_counter() - t0) * 1000.0
                tempos_ms.append(lat_ms)
                erros_det += 1
                registros_imagem.append(
                    {
                        "braco": braco,
                        "imagem": p.name,
                        "modelo_esperado": modelo_esperado,
                        "placa_esperada": placa_esperada,
                        "detectada": False,
                        "erro_etapa": f"deteccao: {exc}",
                        "placa_bruta": "",
                        "placa_final": "",
                        "passou_somente_por_regex": False,
                        "acertou_bruto": False,
                        "acertou_final": False,
                        "cer_bruto": 1.0 if placa_esperada else 0.0,
                        "cer_final": 1.0 if placa_esperada else 0.0,
                        "acuracia_posicional": 0.0,
                        "confianca_ocr": 0.0,
                        "latencia_ms": round(lat_ms, 2),
                        "latencia_ocr_isolada_ms": "",
                        "tokens_detectados": "",
                    }
                )
            except PlacaForaDoCarroException as exc:
                lat_ms = (time.perf_counter() - t0) * 1000.0
                tempos_ms.append(lat_ms)
                fora_carro += 1
                registros_imagem.append(
                    {
                        "braco": braco,
                        "imagem": p.name,
                        "modelo_esperado": modelo_esperado,
                        "placa_esperada": placa_esperada,
                        "detectada": False,
                        "erro_etapa": f"fora_carro: {exc}",
                        "placa_bruta": "",
                        "placa_final": "",
                        "passou_somente_por_regex": False,
                        "acertou_bruto": False,
                        "acertou_final": False,
                        "cer_bruto": 1.0 if placa_esperada else 0.0,
                        "cer_final": 1.0 if placa_esperada else 0.0,
                        "acuracia_posicional": 0.0,
                        "confianca_ocr": 0.0,
                        "latencia_ms": round(lat_ms, 2),
                        "latencia_ocr_isolada_ms": "",
                        "tokens_detectados": "",
                    }
                )
            except Exception as exc:
                lat_ms = (time.perf_counter() - t0) * 1000.0
                tempos_ms.append(lat_ms)
                erros_gerais += 1
                registros_imagem.append(
                    {
                        "braco": braco,
                        "imagem": p.name,
                        "modelo_esperado": modelo_esperado,
                        "placa_esperada": placa_esperada,
                        "detectada": False,
                        "erro_etapa": f"erro: {type(exc).__name__}: {exc}",
                        "placa_bruta": "",
                        "placa_final": "",
                        "passou_somente_por_regex": False,
                        "acertou_bruto": False,
                        "acertou_final": False,
                        "cer_bruto": 1.0 if placa_esperada else 0.0,
                        "cer_final": 1.0 if placa_esperada else 0.0,
                        "acuracia_posicional": 0.0,
                        "confianca_ocr": 0.0,
                        "latencia_ms": round(lat_ms, 2),
                        "latencia_ocr_isolada_ms": "",
                        "tokens_detectados": "",
                    }
                )
    finally:
        telemetria_resumo = coletor.parar()

    tempo_total_s = time.perf_counter() - t_inicio
    mem_depois = medir_memoria_processo()
    resumo = _consolidar_resumo_braco(
        braco=braco,
        descricao=descricao,
        registros_imagem=registros_imagem,
        rotulos=rotulos,
        imagens=imagens,
        tempos_ms=tempos_ms,
        tempos_ocr_isolados_ms=[],
        erros_det=erros_det,
        fora_carro=fora_carro,
        erros_gerais=erros_gerais,
        validas_regex=validas_regex,
        passou_somente_por_regex=passou_regex,
        tempo_total_s=tempo_total_s,
        tamanho_modelos_mb=tamanho_mb,
        mem_depois=mem_depois,
        telemetria_resumo=telemetria_resumo,
        backend_ocr=f"YOLO26_{preset}",
    )
    return resumo, registros_imagem


def _preparar_crop_pipeline(
    imagem_bgr: np.ndarray,
    modelo_detector: Any,
    device: str = "cpu",
) -> np.ndarray:
    """Executa Etapa 1 + Etapa 1.5 + Etapa 1.6 do pipeline modular para obter o crop."""
    crop_placa, _, _, conf_det = pipeline.detectar_e_validar_placa(
        imagem_bgr,
        modelo_detector,
        salvar_resultados=False,
        device=device,
    )
    crop_retificado = corrigir_perspectiva_placa(
        crop_placa,
        aplicar_sempre=False,
        threshold_angulo=3.0,
        debug=False,
    )
    return aplicar_melhorias_condicionais(crop_retificado, conf_det)


def avaliar_braco_yolo26_ocr(
    braco: str,
    descricao: str,
    modo: str,
    modelo_text_path: str | Path,
    modelo_rec_path: str | Path,
    imagens: list[Path],
    rotulos: dict[str, Any],
    detector_crop_path: str | Path = "Models/V26/V26Nano/detection.pt",
    imgsz_ocr: int = 640,
    device: str = "cpu",
    telemetria_backend: str = "off",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Executa ``solutions.OCR`` em modo ``full`` (imagem inteira) ou ``crop`` (assistido)."""
    if modo not in {"full", "crop"}:
        raise ValueError(f"Modo inválido '{modo}'. Use 'full' ou 'crop'.")

    ocr_solution, backend_ocr = criar_solucao_yolo26_ocr(
        modelo_det_path=modelo_text_path,
        modelo_rec_path=modelo_rec_path,
        imgsz=imgsz_ocr,
        device=device,
    )

    caminhos_disco: list[str | Path] = [modelo_text_path, modelo_rec_path]
    modelo_detector = None
    if modo == "crop":
        modelo_detector = carregar_modelo_com_cache(str(detector_crop_path), task="detect")
        caminhos_disco.append(detector_crop_path)
    tamanho_mb = calcular_tamanho_em_disco_mb(caminhos_disco)

    if imagens:
        img_warm = cv2.imread(str(imagens[0]))
        if img_warm is not None:
            try:
                if modo == "crop" and modelo_detector is not None:
                    crop_w = _preparar_crop_pipeline(img_warm, modelo_detector, device=device)
                    ocr_solution(crop_w.copy())
                else:
                    ocr_solution(img_warm.copy())
            except Exception:
                pass

    resetar_pico_vram()
    coletor = ColetorTelemetriaHardware(backend=telemetria_backend, intervalo_s=1.0)
    coletor.iniciar()

    registros_imagem: list[dict[str, Any]] = []
    tempos_ms: list[float] = []
    tempos_ocr_isolados_ms: list[float] = []
    erros_det = 0
    fora_carro = 0
    erros_gerais = 0
    validas_regex = 0
    passou_regex = 0

    t_inicio = time.perf_counter()
    try:
        for p in imagens:
            rotulo = rotulos.get(p.name) or {}
            placa_esperada = _formatar_placas_referencia(rotulo)
            modelo_esperado = _formatar_modelo_referencia(rotulo)
            imagem_bgr = cv2.imread(str(p))
            if imagem_bgr is None:
                erros_gerais += 1
                registros_imagem.append(
                    {
                        "braco": braco,
                        "imagem": p.name,
                        "modelo_esperado": modelo_esperado,
                        "placa_esperada": placa_esperada,
                        "detectada": False,
                        "erro_etapa": "erro_leitura_imagem",
                        "placa_bruta": "",
                        "placa_final": "",
                        "passou_somente_por_regex": False,
                        "acertou_bruto": False,
                        "acertou_final": False,
                        "cer_bruto": 1.0 if placa_esperada else 0.0,
                        "cer_final": 1.0 if placa_esperada else 0.0,
                        "acuracia_posicional": 0.0,
                        "confianca_ocr": 0.0,
                        "latencia_ms": 0.0,
                        "latencia_ocr_isolada_ms": "",
                        "tokens_detectados": "",
                    }
                )
                continue

            t0 = time.perf_counter()
            try:
                if modo == "crop":
                    assert modelo_detector is not None
                    crop_proc = _preparar_crop_pipeline(imagem_bgr, modelo_detector, device=device)
                    t_ocr0 = time.perf_counter()
                    res_ocr = ocr_solution(crop_proc.copy())
                    lat_ocr_ms = (time.perf_counter() - t_ocr0) * 1000.0
                    lat_ms = (time.perf_counter() - t0) * 1000.0
                    detectada = True
                else:
                    res_ocr = ocr_solution(imagem_bgr.copy())
                    lat_ms = (time.perf_counter() - t0) * 1000.0
                    lat_ocr_ms = lat_ms
                    detectada = bool(getattr(res_ocr, "texts", None))

                tempos_ms.append(lat_ms)
                tempos_ocr_isolados_ms.append(lat_ocr_ms)

                cand = extrair_candidato_placa_ocr(getattr(res_ocr, "texts", []) or [])
                if modo == "full":
                    detectada = bool(cand["placa_bruta"])

                if not detectada:
                    erros_det += 1

                if cand["valida_corrigida"]:
                    validas_regex += 1

                acertou_bruto = comparar_placa_com_rotulo(cand["placa_bruta"], rotulo)
                acertou_final = comparar_placa_com_rotulo(cand["placa_corrigida"], rotulo)
                somente_regex = (not acertou_bruto) and acertou_final
                if somente_regex:
                    passou_regex += 1

                registros_imagem.append(
                    {
                        "braco": braco,
                        "imagem": p.name,
                        "modelo_esperado": modelo_esperado,
                        "placa_esperada": placa_esperada,
                        "detectada": detectada,
                        "erro_etapa": "" if detectada else "sem_texto_detectado",
                        "placa_bruta": cand["placa_bruta"],
                        "placa_final": cand["placa_corrigida"],
                        "passou_somente_por_regex": somente_regex,
                        "acertou_bruto": acertou_bruto,
                        "acertou_final": acertou_final,
                        "cer_bruto": calcular_cer(cand["placa_bruta"], rotulo),
                        "cer_final": calcular_cer(cand["placa_corrigida"], rotulo),
                        "acuracia_posicional": calcular_acuracia_posicional(
                            cand["placa_corrigida"], rotulo
                        ),
                        "confianca_ocr": cand["confianca_media"],
                        "latencia_ms": round(lat_ms, 2),
                        "latencia_ocr_isolada_ms": round(lat_ocr_ms, 2),
                        "tokens_detectados": "|".join(cand["tokens_detectados"]),
                    }
                )
            except ValueError as exc:
                lat_ms = (time.perf_counter() - t0) * 1000.0
                tempos_ms.append(lat_ms)
                erros_det += 1
                registros_imagem.append(
                    {
                        "braco": braco,
                        "imagem": p.name,
                        "modelo_esperado": modelo_esperado,
                        "placa_esperada": placa_esperada,
                        "detectada": False,
                        "erro_etapa": f"deteccao_crop: {exc}",
                        "placa_bruta": "",
                        "placa_final": "",
                        "passou_somente_por_regex": False,
                        "acertou_bruto": False,
                        "acertou_final": False,
                        "cer_bruto": 1.0 if placa_esperada else 0.0,
                        "cer_final": 1.0 if placa_esperada else 0.0,
                        "acuracia_posicional": 0.0,
                        "confianca_ocr": 0.0,
                        "latencia_ms": round(lat_ms, 2),
                        "latencia_ocr_isolada_ms": "",
                        "tokens_detectados": "",
                    }
                )
            except PlacaForaDoCarroException as exc:
                lat_ms = (time.perf_counter() - t0) * 1000.0
                tempos_ms.append(lat_ms)
                fora_carro += 1
                registros_imagem.append(
                    {
                        "braco": braco,
                        "imagem": p.name,
                        "modelo_esperado": modelo_esperado,
                        "placa_esperada": placa_esperada,
                        "detectada": False,
                        "erro_etapa": f"fora_carro: {exc}",
                        "placa_bruta": "",
                        "placa_final": "",
                        "passou_somente_por_regex": False,
                        "acertou_bruto": False,
                        "acertou_final": False,
                        "cer_bruto": 1.0 if placa_esperada else 0.0,
                        "cer_final": 1.0 if placa_esperada else 0.0,
                        "acuracia_posicional": 0.0,
                        "confianca_ocr": 0.0,
                        "latencia_ms": round(lat_ms, 2),
                        "latencia_ocr_isolada_ms": "",
                        "tokens_detectados": "",
                    }
                )
            except Exception as exc:
                lat_ms = (time.perf_counter() - t0) * 1000.0
                tempos_ms.append(lat_ms)
                erros_gerais += 1
                registros_imagem.append(
                    {
                        "braco": braco,
                        "imagem": p.name,
                        "modelo_esperado": modelo_esperado,
                        "placa_esperada": placa_esperada,
                        "detectada": False,
                        "erro_etapa": f"erro: {type(exc).__name__}: {exc}",
                        "placa_bruta": "",
                        "placa_final": "",
                        "passou_somente_por_regex": False,
                        "acertou_bruto": False,
                        "acertou_final": False,
                        "cer_bruto": 1.0 if placa_esperada else 0.0,
                        "cer_final": 1.0 if placa_esperada else 0.0,
                        "acuracia_posicional": 0.0,
                        "confianca_ocr": 0.0,
                        "latencia_ms": round(lat_ms, 2),
                        "latencia_ocr_isolada_ms": "",
                        "tokens_detectados": "",
                    }
                )
    finally:
        telemetria_resumo = coletor.parar()

    tempo_total_s = time.perf_counter() - t_inicio
    mem_depois = medir_memoria_processo()
    resumo = _consolidar_resumo_braco(
        braco=braco,
        descricao=descricao,
        registros_imagem=registros_imagem,
        rotulos=rotulos,
        imagens=imagens,
        tempos_ms=tempos_ms,
        tempos_ocr_isolados_ms=tempos_ocr_isolados_ms,
        erros_det=erros_det,
        fora_carro=fora_carro,
        erros_gerais=erros_gerais,
        validas_regex=validas_regex,
        passou_somente_por_regex=passou_regex,
        tempo_total_s=tempo_total_s,
        tamanho_modelos_mb=tamanho_mb,
        mem_depois=mem_depois,
        telemetria_resumo=telemetria_resumo,
        backend_ocr=backend_ocr,
    )
    return resumo, registros_imagem


def _montar_especificacoes_bracos(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Resolve lista ordenada de braços experimentais a partir dos argumentos CLI."""
    bracos_solicitados = list(args.bracos)
    ft_legado = getattr(args, "modelo_yolo26_ocr_ft", None)
    ft_crop = getattr(args, "modelo_yolo26_ocr_ft_crop", None) or ft_legado
    ft_full = getattr(args, "modelo_yolo26_ocr_ft_full", None) or ft_legado
    todos_ft = bool(getattr(args, "todos_ft_disponiveis", False))

    if todos_ft or ("yolo26_ocr_ft_crop" in bracos_solicitados and ft_crop is None):
        if ft_crop is None and MODELO_FT_CROP_PADRAO.is_file():
            ft_crop = MODELO_FT_CROP_PADRAO
    if todos_ft or ("yolo26_ocr_ft_full" in bracos_solicitados and ft_full is None):
        if ft_full is None and MODELO_FT_FULL_PADRAO.is_file():
            ft_full = MODELO_FT_FULL_PADRAO

    if getattr(args, "modelo_yolo26_ocr_ft_full", None) or ft_legado or (todos_ft and ft_full is not None):
        if "yolo26_ocr_ft_full" not in bracos_solicitados:
            bracos_solicitados.append("yolo26_ocr_ft_full")
    if getattr(args, "modelo_yolo26_ocr_ft_crop", None) or ft_legado or (todos_ft and ft_crop is not None):
        if "yolo26_ocr_ft_crop" not in bracos_solicitados:
            bracos_solicitados.append("yolo26_ocr_ft_crop")

    catalogo: dict[str, dict[str, Any]] = {
        "baseline_m_n_m_m": {
            "tipo": "pipeline",
            "descricao": "Pipeline baseline M-N-M-M (cls YOLO 320, OCR 640)",
            "preset": "M-N-M-M",
            "usar_hsv": False,
            "imgsz_cls": 320,
        },
        "otimizado_n_n_n_n_hsv": {
            "tipo": "pipeline",
            "descricao": "Pipeline embarcado otimizado N-N-N-N (cls HSV + fallback 224, OCR 640)",
            "preset": "N-N-N-N",
            "usar_hsv": True,
            "imgsz_cls": 224,
        },
        "yolo26_ocr_puro_full": {
            "tipo": "yolo26_ocr",
            "descricao": "YOLO26-OCR puro (yolo26n-text + PP-OCRv6) na imagem inteira",
            "modo": "full",
            "modelo_text": args.modelo_yolo26_ocr,
        },
        "yolo26_ocr_puro_crop": {
            "tipo": "yolo26_ocr",
            "descricao": "Detector Nano + pré-processamento + YOLO26-OCR puro no crop da placa",
            "modo": "crop",
            "modelo_text": args.modelo_yolo26_ocr,
        },
        "yolo26_ocr_ft_full": {
            "tipo": "yolo26_ocr",
            "descricao": "YOLO26-OCR fine-tuned (veiculo_placa_inteira) + PP-OCRv6 na imagem inteira",
            "modo": "full",
            "modelo_text": ft_full,
        },
        "yolo26_ocr_ft_crop": {
            "tipo": "yolo26_ocr",
            "descricao": "Detector Nano + pré-processamento + YOLO26-OCR fine-tuned (crops_linha_placa) no crop",
            "modo": "crop",
            "modelo_text": ft_crop,
        },
    }

    especificacoes = []
    for nome in bracos_solicitados:
        if nome not in catalogo:
            raise ValueError(f"Braço desconhecido: '{nome}'. Opções: {', '.join(catalogo)}")
        spec = dict(catalogo[nome])
        spec["braco"] = nome
        if spec["tipo"] == "yolo26_ocr" and not spec["modelo_text"]:
            flag_dica = "--modelo-yolo26-ocr-ft-crop" if spec["modo"] == "crop" else "--modelo-yolo26-ocr-ft-full"
            raise ValueError(f"Braço '{nome}' exige {flag_dica} (ou --modelo-yolo26-ocr-ft).")
        especificacoes.append(spec)
    return especificacoes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark comparativo controlado do ANPRPipeline contra YOLO26-OCR (C5-03)"
    )
    parser.add_argument(
        "--bracos",
        nargs="+",
        default=BRACOS_PADRAO,
        help="Braços a avaliar (padrão: baseline_m_n_m_m, otimizado_n_n_n_n_hsv, yolo26_ocr_puro_full, yolo26_ocr_puro_crop).",
    )
    parser.add_argument(
        "--modelo-yolo26-ocr",
        type=Path,
        default=Path("Models/YOLO26_OCR/yolo26n-text.pt"),
        help="Peso YOLO26-Text zero-shot oficial.",
    )
    parser.add_argument(
        "--modelo-rec-onnx",
        type=Path,
        default=Path("Models/YOLO26_OCR/PP-OCRv6_medium_rec.onnx"),
        help="Peso ONNX oficial do reconhecedor PP-OCRv6.",
    )
    parser.add_argument(
        "--modelo-yolo26-ocr-ft",
        type=Path,
        default=None,
        help="Peso único YOLO26-Text fine-tuned (legado; aplica em yolo26_ocr_ft_full e yolo26_ocr_ft_crop).",
    )
    parser.add_argument(
        "--modelo-yolo26-ocr-ft-crop",
        type=Path,
        default=None,
        help="Peso YOLO26-Text fine-tuned em crops_linha_placa; ativa yolo26_ocr_ft_crop.",
    )
    parser.add_argument(
        "--modelo-yolo26-ocr-ft-full",
        type=Path,
        default=None,
        help="Peso YOLO26-Text fine-tuned em veiculo_placa_inteira; ativa yolo26_ocr_ft_full.",
    )
    parser.add_argument(
        "--todos-ft-disponiveis",
        action="store_true",
        help="Ativa automaticamente os braços fine-tuned cujos pesos padrão existam em Models/YOLO26_OCR/.",
    )
    parser.add_argument(
        "--detector-crop",
        type=Path,
        default=Path("Models/V26/V26Nano/detection.pt"),
        help="Detector usado no estágio de crop dos braços yolo26_ocr_*_crop.",
    )
    parser.add_argument("--imgsz-yolo26-ocr", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dataset-dir", type=Path, default=Path("Dataset/Test"))
    parser.add_argument("--rotulos", type=Path, default=Path("Dataset/dataset_rotulos.json"))
    parser.add_argument(
        "--saida-dir",
        type=Path,
        default=Path("Benchmark/resultados_experimentos/c5_03_yolo26_ocr"),
    )
    parser.add_argument(
        "--telemetria",
        default="auto",
        choices=("auto", "off", "tegrastats", "vcgencmd", "thermal_sysfs"),
    )
    parser.add_argument("--limite", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    especificacoes = _montar_especificacoes_bracos(args)
    imagens = listar_imagens_avaliacao(args.dataset_dir, limite=args.limite)
    rotulos = carregar_rotulos(str(args.rotulos))

    if args.dry_run:
        print(
            f"[DRY-RUN] {EXPERIMENTO_ID}: {len(especificacoes)} braços × {len(imagens)} imagens "
            f"-> {args.saida_dir}"
        )
        for spec in especificacoes:
            print(f"  - {spec['braco']}: {spec['descricao']}")
        return

    inicio_exp = time.perf_counter()
    resumos: list[dict[str, Any]] = []
    detalhes_imagem: list[dict[str, Any]] = []

    for idx, spec in enumerate(especificacoes, start=1):
        print(f"\n[{idx}/{len(especificacoes)}] Avaliando {spec['braco']}: {spec['descricao']}...")
        limpar_cache()
        gc.collect()

        if spec["tipo"] == "pipeline":
            resumo, por_img = avaliar_braco_pipeline(
                braco=spec["braco"],
                descricao=spec["descricao"],
                preset=spec["preset"],
                usar_hsv=spec["usar_hsv"],
                imgsz_cls=spec["imgsz_cls"],
                imagens=imagens,
                rotulos=rotulos,
                device=args.device,
                telemetria_backend=args.telemetria,
            )
        else:
            resumo, por_img = avaliar_braco_yolo26_ocr(
                braco=spec["braco"],
                descricao=spec["descricao"],
                modo=spec["modo"],
                modelo_text_path=spec["modelo_text"],
                modelo_rec_path=args.modelo_rec_onnx,
                imagens=imagens,
                rotulos=rotulos,
                detector_crop_path=args.detector_crop,
                imgsz_ocr=args.imgsz_yolo26_ocr,
                device=args.device,
                telemetria_backend=args.telemetria,
            )

        resumos.append(resumo)
        detalhes_imagem.extend(por_img)
        print(
            f"  -> ExactMatch: {resumo['ocr_ok']}/{resumo['total_imagens']} ({resumo['ocr_pct']:.2f}%) | "
            f"Bruto: {resumo['ocr_bruto_pct']:.2f}% (+Regex={resumo['passou_somente_por_regex']}) | "
            f"CER={resumo['cer_medio_global']:.4f} | "
            f"Latência={resumo['latencia_media_ms']:.1f} ms ({resumo['fps']:.2f} FPS) | "
            f"Disco={resumo['tamanho_modelos_mb']:.2f} MiB"
        )

    duracao_s = time.perf_counter() - inicio_exp
    metadados = montar_metadados_experimento(
        experimento_id=EXPERIMENTO_ID,
        script_origem="Benchmark/experimentos/comparar_yolo26_ocr.py",
        objetivo=OBJETIVO,
        justificativa=JUSTIFICATIVA_CIENTIFICA,
        metodologia=METODOLOGIA,
        duracao_execucao_s=duracao_s,
        parametros={
            "bracos": [s["braco"] for s in especificacoes],
            "modelo_yolo26_ocr": str(args.modelo_yolo26_ocr),
            "modelo_rec_onnx": str(args.modelo_rec_onnx),
            "modelo_yolo26_ocr_ft": str(args.modelo_yolo26_ocr_ft) if args.modelo_yolo26_ocr_ft else None,
            "modelo_yolo26_ocr_ft_crop": (
                str(args.modelo_yolo26_ocr_ft_crop)
                if args.modelo_yolo26_ocr_ft_crop
                else next(
                    (str(s["modelo_text"]) for s in especificacoes if s["braco"] == "yolo26_ocr_ft_crop"),
                    None,
                )
            ),
            "modelo_yolo26_ocr_ft_full": (
                str(args.modelo_yolo26_ocr_ft_full)
                if args.modelo_yolo26_ocr_ft_full
                else next(
                    (str(s["modelo_text"]) for s in especificacoes if s["braco"] == "yolo26_ocr_ft_full"),
                    None,
                )
            ),
            "detector_crop": str(args.detector_crop),
            "imgsz_yolo26_ocr": args.imgsz_yolo26_ocr,
            "device": args.device,
            "telemetria": args.telemetria,
            "total_imagens": len(imagens),
            "reconhecedor_nativo_disponivel": _suporta_text_recognizer_nativo(),
        },
        origem_dados={
            "dataset_dir": str(args.dataset_dir),
            "rotulos_json": str(args.rotulos),
        },
    )
    metadados["resumo_comparativo"] = resumos
    metadados["compatibilidade_exportacao"] = tabela_compatibilidade_exportacao()

    args.saida_dir.mkdir(parents=True, exist_ok=True)
    resumos_csv = anexar_colunas_metadados_csv(resumos, metadados)
    salvar_csv_experimento(resumos_csv, COLUNAS_RESUMO_CSV, args.saida_dir / "comparativo_resumo.csv")
    salvar_csv_experimento(
        detalhes_imagem,
        COLUNAS_POR_IMAGEM,
        args.saida_dir / "comparativo_por_imagem.csv",
    )
    salvar_csv_experimento(
        tabela_compatibilidade_exportacao(),
        ["arquitetura", "tensorrt_jetson", "onnx_cpu_gpu", "ncnn_rpi5", "requisitos_runtime", "observacoes"],
        args.saida_dir / "compatibilidade_exportacao.csv",
    )
    salvar_metadados_json(metadados, args.saida_dir / "metadados.json")

    print(f"\nExperimento {EXPERIMENTO_ID} concluído em {duracao_s:.2f} s -> {args.saida_dir}")


if __name__ == "__main__":
    main()
