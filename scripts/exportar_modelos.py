"""
Script CLI reprodutível para exportar os modelos YOLO26 do ANPRPipeline
para ONNX, NCNN (Raspberry Pi 5 / ARM NEON) e TensorRT (Jetson Orin Nano).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any, Iterable, Sequence


FAMILIAS = ("detection", "classification", "mercosur", "renavam")
FAMILIAS_OCR = frozenset({"mercosur", "renavam"})
FORMATOS_SUPORTADOS = ("onnx", "ncnn", "engine")

TAMANHOS_MAPA = {
    "N": "V26Nano",
    "S": "V26Small",
    "M": "V26Medium",
    "L": "V26Large",
    "X": "V26ExtraLarge",
}

PRESETS = {
    "M-N-M-M": {
        "detection": "M",
        "classification": "N",
        "mercosur": "M",
        "renavam": "M",
    },
    "S-N-S-S": {
        "detection": "S",
        "classification": "N",
        "mercosur": "S",
        "renavam": "S",
    },
    "N-N-S-S": {
        "detection": "N",
        "classification": "N",
        "mercosur": "S",
        "renavam": "S",
    },
    "N-N-N-N": {
        "detection": "N",
        "classification": "N",
        "mercosur": "N",
        "renavam": "N",
    },
}

IMGSZ_PADRAO = {
    "detection": 640,
    "classification": 320,
    "mercosur": 640,
    "renavam": 640,
}

IOU_OCR_REFERENCIA = 0.25
PRECISOES_VALIDAS = ("fp32", "fp16", "int8")
METODOS_CALIBRACAO_ONNX = ("minmax", "entropy", "percentile")
OPS_QUANTIZACAO_ONNX = frozenset(
    {
        "QuantizeLinear",
        "DequantizeLinear",
        "QLinearConv",
        "QLinearMatMul",
        "ConvInteger",
        "MatMulInteger",
        "DynamicQuantizeLinear",
    }
)


def _validar_familia(familia: str) -> str:
    if familia not in FAMILIAS:
        raise ValueError(
            f"Família inválida '{familia}'. Opções válidas: {', '.join(FAMILIAS)}."
        )
    return familia


def _validar_formato(formato: str) -> str:
    fmt = str(formato).strip().lower()
    if fmt not in FORMATOS_SUPORTADOS:
        raise ValueError(
            f"Formato inválido '{formato}'. Opções válidas: {', '.join(FORMATOS_SUPORTADOS)}."
        )
    return fmt


def resolver_tamanhos_por_familia(
    preset: str | None = "M-N-M-M",
    tamanho: str | None = None,
) -> dict[str, str]:
    """
    Resolve a letra de tamanho (N, S, M, L, X) para cada família do pipeline.
    """
    if tamanho is not None:
        letra = str(tamanho).strip().upper()
        if letra not in TAMANHOS_MAPA:
            raise ValueError(
                f"Tamanho inválido '{tamanho}'. Opções válidas: {', '.join(TAMANHOS_MAPA)}."
            )
        return {familia: letra for familia in FAMILIAS}

    chave_preset = str(preset or "M-N-M-M").strip().upper()
    if chave_preset not in PRESETS:
        raise ValueError(
            f"Preset inválido '{preset}'. Opções válidas: {', '.join(PRESETS)}."
        )
    return dict(PRESETS[chave_preset])


def resolver_modelos_alvo(
    models_dir: str | Path = "Models",
    familias: Iterable[str] = FAMILIAS,
    preset: str | None = "M-N-M-M",
    tamanho: str | None = None,
) -> dict[str, Path]:
    """
    Resolve os caminhos `.pt` de entrada em `Models/V26/<Tamanho>/<familia>.pt`.
    """
    tamanhos = resolver_tamanhos_por_familia(preset=preset, tamanho=tamanho)
    base = Path(models_dir)
    alvos: dict[str, Path] = {}

    for familia in familias:
        _validar_familia(familia)
        pasta_tamanho = TAMANHOS_MAPA[tamanhos[familia]]
        alvos[familia] = base / "V26" / pasta_tamanho / f"{familia}.pt"

    return alvos


def resolver_imgsz_por_familia(
    imgsz_detection: int | None = None,
    imgsz_classification: int | None = None,
    imgsz_mercosur: int | None = None,
    imgsz_renavam: int | None = None,
) -> dict[str, int]:
    """
    Retorna o dicionário de resoluções (`imgsz`) validadas por família.
    """
    valores = {
        "detection": IMGSZ_PADRAO["detection"] if imgsz_detection is None else imgsz_detection,
        "classification": (
            IMGSZ_PADRAO["classification"]
            if imgsz_classification is None
            else imgsz_classification
        ),
        "mercosur": IMGSZ_PADRAO["mercosur"] if imgsz_mercosur is None else imgsz_mercosur,
        "renavam": IMGSZ_PADRAO["renavam"] if imgsz_renavam is None else imgsz_renavam,
    }
    for familia, valor in valores.items():
        if isinstance(valor, bool) or not isinstance(valor, int) or valor <= 0:
            raise ValueError(
                f"imgsz inválido para '{familia}': {valor}. Informe um inteiro positivo."
            )
    return valores


def validar_compatibilidade_end2end(
    familia: str,
    formato: str,
    ocr_end2end: bool = False,
) -> dict[str, Any]:
    """
    Valida a semântica de `end2end` na exportação YOLO26 frente ao `pipeline.py`.

    Em `detectar_e_ler_caracteres()`, o OCR usa `end2end=False, iou=0.25` (ramo
    `one2many` + NMS externo). Se o OCR for exportado com `end2end=True` para
    ONNX/TensorRT, o grafo congela o ramo `one2one` `(B, max_det, 6)` e o NMS
    com `iou=0.25` passa a ser ignorado silenciosamente em tempo de inferência.
    """
    _validar_familia(familia)
    fmt = _validar_formato(formato)

    avisos: list[str] = []

    if familia == "classification":
        return {
            "familia": familia,
            "formato": fmt,
            "end2end_export": None,
            "compativel_pipeline_ocr": True,
            "iou_referencia_pipeline": None,
            "avisos": avisos,
        }

    if familia in FAMILIAS_OCR:
        if fmt == "ncnn":
            if ocr_end2end:
                avisos.append(
                    "NCNN não suporta o operador topk do ramo one2one; "
                    "o Ultralytics força end2end=False automaticamente (ramo one2many)."
                )
            return {
                "familia": familia,
                "formato": fmt,
                "end2end_export": False,
                "compativel_pipeline_ocr": True,
                "iou_referencia_pipeline": IOU_OCR_REFERENCIA,
                "avisos": avisos,
            }

        if ocr_end2end:
            avisos.append(
                f"CRÍTICO: exportar OCR ('{familia}') para {fmt.upper()} com end2end=True "
                "congela o ramo one2one (saída (B, max_det, 6)) e faz o pipeline.py "
                "ignorar silenciosamente end2end=False, iou=0.25 na inferência."
            )
        return {
            "familia": familia,
            "formato": fmt,
            "end2end_export": bool(ocr_end2end),
            "compativel_pipeline_ocr": not bool(ocr_end2end),
            "iou_referencia_pipeline": IOU_OCR_REFERENCIA,
            "avisos": avisos,
        }

    # familia == "detection"
    if fmt == "ncnn":
        avisos.append(
            "NCNN desabilita o ramo end2end (one2one) por ausência de suporte a topk; "
            "a detecção usará o ramo one2many com NMS externo no backend."
        )
        return {
            "familia": familia,
            "formato": fmt,
            "end2end_export": False,
            "compativel_pipeline_ocr": True,
            "iou_referencia_pipeline": None,
            "avisos": avisos,
        }

    return {
        "familia": familia,
        "formato": fmt,
        "end2end_export": True,
        "compativel_pipeline_ocr": True,
        "iou_referencia_pipeline": None,
        "avisos": avisos,
    }


def montar_argumentos_exportacao(
    familia: str,
    formato: str,
    imgsz: int,
    batch: int = 1,
    half: bool | None = None,
    int8: bool = False,
    data: str | Path | None = None,
    simplify: bool | None = None,
    dynamic: bool = False,
    opset: int | None = None,
    workspace: float | None = None,
    device: str | None = None,
    ocr_end2end: bool = False,
) -> dict[str, Any]:
    """
    Monta o dicionário de argumentos para `YOLO(...).export(**args)`.
    """
    _validar_familia(familia)
    fmt = _validar_formato(formato)

    if isinstance(imgsz, bool) or not isinstance(imgsz, int) or imgsz <= 0:
        raise ValueError(f"imgsz inválido: {imgsz}. Informe um inteiro positivo.")
    if isinstance(batch, bool) or not isinstance(batch, int) or batch < 1:
        raise ValueError(f"batch inválido: {batch}. Informe um inteiro >= 1.")

    if half is None:
        half_efetivo = (not bool(int8)) if fmt == "engine" else False
    else:
        half_efetivo = bool(half)

    if half_efetivo and bool(int8):
        raise ValueError(
            "Não é permitido combinar half=True e int8=True na mesma exportação."
        )

    quantize_efetivo = 8 if bool(int8) else (16 if half_efetivo else None)

    args: dict[str, Any] = {
        "format": fmt,
        "imgsz": int(imgsz),
        "batch": int(batch),
        "dynamic": bool(dynamic),
        "quantize": quantize_efetivo,
    }

    if fmt == "onnx":
        args["simplify"] = True if simplify is None else bool(simplify)
        if opset is not None:
            args["opset"] = int(opset)

    if fmt == "engine" and workspace is not None:
        args["workspace"] = float(workspace)

    if quantize_efetivo == 8 and data is not None:
        args["data"] = str(data)

    if device is not None:
        args["device"] = str(device)

    if familia != "classification":
        compat = validar_compatibilidade_end2end(
            familia=familia,
            formato=fmt,
            ocr_end2end=ocr_end2end,
        )
        # API unificada Ultralytics >= 8.4.225:
        # nms=False ativa ramo end2end (one2one); nms=None exporta ramo bruto one2many (preserva iou=0.25 no OCR)
        args["nms"] = False if compat["end2end_export"] else None

    return args


def inferir_precisao(args_export: dict[str, Any]) -> str:
    """
    Retorna a precisão efetiva (`int8`, `fp16` ou `fp32`) a partir dos argumentos.
    """
    quantize = args_export.get("quantize")
    if quantize == 8 or args_export.get("int8"):
        return "int8"
    if quantize == 16 or args_export.get("half"):
        return "fp16"
    return "fp32"


def calcular_tamanho_mb(caminho: str | Path | None) -> float | None:
    """
    Calcula o tamanho em MiB de um arquivo ou diretório de modelo (ex.: NCNN).
    """
    if caminho is None:
        return None
    p = Path(caminho)
    if not p.exists():
        return None
    if p.is_file():
        total_bytes = p.stat().st_size
    elif p.is_dir():
        total_bytes = sum(item.stat().st_size for item in p.rglob("*") if item.is_file())
    else:
        return None
    return round(total_bytes / (1024 * 1024), 4)


def construir_registro_metadados(
    familia: str,
    formato: str,
    caminho_origem: Path,
    caminho_exportado: Path | None,
    args_export: dict[str, Any],
    compatibilidade_end2end: dict[str, Any],
    status: str,
    end2end_checkpoint: bool | None = None,
    inspecao_quantizacao: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Constrói o registro estruturado de metadados para um artefato exportado.
    """
    registro = {
        "familia": familia,
        "formato": formato,
        "modelo_origem": str(caminho_origem),
        "tamanho_origem_mb": calcular_tamanho_mb(caminho_origem),
        "end2end_checkpoint": end2end_checkpoint,
        "artefato_exportado": str(caminho_exportado) if caminho_exportado else None,
        "tamanho_mb": calcular_tamanho_mb(caminho_exportado),
        "imgsz": args_export["imgsz"],
        "batch": args_export["batch"],
        "precisao": inferir_precisao(args_export),
        "argumentos_exportacao": dict(args_export),
        "compatibilidade_end2end": dict(compatibilidade_end2end),
        "status": status,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    if inspecao_quantizacao is not None:
        registro["inspecao_quantizacao"] = inspecao_quantizacao
    return registro


def resolver_data_calibracao(familia: str, calibracao_dir: str | Path) -> Path:
    """
    Resolve o caminho de calibração PTQ (`data`) para a família:
    diretório `classification` (ImageFolder `train/`+`val/`) para classificação
    ou `calibracao_<familia>.yaml` para modelos de detecção/OCR.
    """
    _validar_familia(familia)
    base = Path(calibracao_dir)
    if familia == "classification":
        return base / "classification"
    return base / f"calibracao_{familia}.yaml"


def parsear_precisao_por_familia(itens: Sequence[str] | None) -> dict[str, str]:
    """
    Faz parse de especificações no formato `familia=precisao` (ex.: `detection=int8`).
    """
    if not itens:
        return {}
    resultado: dict[str, str] = {}
    for item in itens:
        texto = str(item).strip()
        if "=" not in texto:
            raise ValueError(
                f"Especificação inválida '{item}'. Use o formato familia=precisao "
                f"(ex.: detection=int8). Precisões válidas: {', '.join(PRECISOES_VALIDAS)}."
            )
        familia_raw, precisao_raw = texto.split("=", 1)
        familia = _validar_familia(familia_raw.strip().lower())
        precisao = precisao_raw.strip().lower()
        if precisao not in PRECISOES_VALIDAS:
            raise ValueError(
                f"Precisão inválida '{precisao}' para '{familia}'. "
                f"Opções válidas: {', '.join(PRECISOES_VALIDAS)}."
            )
        resultado[familia] = precisao
    return resultado


def inspecionar_artefato_onnx(caminho_onnx: str | Path) -> dict[str, Any]:
    """
    Inspeciona um arquivo `.onnx` para comprovar presença real de nós de quantização
    (QDQ / QLinear), dtypes dos inicializadores e `metadata_props` críticos.
    """
    import onnx
    from onnx import TensorProto

    p = Path(caminho_onnx)
    if not p.is_file():
        raise FileNotFoundError(f"Arquivo ONNX não encontrado para inspeção: {p}")

    modelo = onnx.load(str(p), load_external_data=False)
    nos_q: dict[str, int] = {}
    for node in modelo.graph.node:
        if node.op_type in OPS_QUANTIZACAO_ONNX:
            nos_q[node.op_type] = nos_q.get(node.op_type, 0) + 1

    dtype_nomes = {val: key for key, val in TensorProto.DataType.items()}
    inicializadores_dtype: dict[str, int] = {}
    for init in modelo.graph.initializer:
        nome_dtype = dtype_nomes.get(init.data_type, f"TYPE_{init.data_type}")
        inicializadores_dtype[nome_dtype] = inicializadores_dtype.get(nome_dtype, 0) + 1

    chaves_criticas = {"end2end", "task", "imgsz", "batch", "stride", "names"}
    meta_props = {
        prop.key: prop.value
        for prop in modelo.metadata_props
        if prop.key in chaves_criticas
    }

    total_nos_q = sum(nos_q.values())
    tem_int8 = any(k in inicializadores_dtype for k in ("INT8", "UINT8"))
    tem_fp16 = "FLOAT16" in inicializadores_dtype

    return {
        "total_nos_grafo": len(modelo.graph.node),
        "nos_quantizacao": {"total": total_nos_q, "por_op": nos_q},
        "inicializadores_por_dtype": inicializadores_dtype,
        "quantizado_int8": total_nos_q > 0 or tem_int8,
        "convertido_fp16": tem_fp16,
        "metadata_props": {k: v for k, v in meta_props.items() if k != "names"},
        "possui_names_embutido": "names" in meta_props,
    }


def _garantir_metadados_onnx(
    caminho_onnx: Path,
    modelo_yolo: Any,
    imgsz: int,
    batch: int,
    end2end_efetivo: bool | None,
) -> None:
    """
    Garante que `metadata_props` críticos (`end2end`, `task`, `names`, `imgsz`,
    `batch`, `stride`) estejam presentes no `.onnx` após quantização estática ORT.
    """
    import onnx

    modelo = onnx.load(str(caminho_onnx))
    existentes = {prop.key: prop for prop in modelo.metadata_props}
    faltantes = {"task", "names", "imgsz", "batch", "stride"} - set(existentes)
    if end2end_efetivo is not None and "end2end" not in existentes:
        faltantes.add("end2end")

    if not faltantes:
        return

    valores_esperados = {
        "task": str(getattr(modelo_yolo, "task", "detect")),
        "names": str(getattr(modelo_yolo, "names", {})),
        "imgsz": str([int(imgsz), int(imgsz)]),
        "batch": str(int(batch)),
        "stride": str(int(max(getattr(modelo_yolo.model, "stride", [32])))),
    }
    if end2end_efetivo is not None:
        valores_esperados["end2end"] = str(bool(end2end_efetivo))

    alterado = False
    for chave in sorted(faltantes):
        if chave in valores_esperados:
            prop = modelo.metadata_props.add()
            prop.key = chave
            prop.value = valores_esperados[chave]
            alterado = True

    if alterado:
        onnx.save(modelo, str(caminho_onnx))


def identificar_nos_cabeca_detect(modelo_onnx: Any) -> tuple[str | None, list[str]]:
    """
    Identifica o prefixo da cabeça `Detect` (ex.: `/model.23/`) pelo último nó
    do grafo ONNX e retorna `(prefixo, lista_de_nos_para_excluir)`.
    """
    if not getattr(modelo_onnx, "graph", None) or not modelo_onnx.graph.node:
        return None, []
    ultimo_nome = modelo_onnx.graph.node[-1].name or ""
    match = re.match(r"^(/model\.\d+/)", ultimo_nome)
    if not match:
        return None, []
    prefixo = match.group(1)
    nos = [no.name for no in modelo_onnx.graph.node if (no.name or "").startswith(prefixo)]
    return prefixo, nos


def carregar_imagens_calibracao_yaml(caminho_yaml: str | Path) -> list[Path]:
    """
    Carrega os caminhos ordenados de imagens de calibração a partir de um YAML YOLO.
    """
    import yaml

    yaml_path = Path(caminho_yaml)
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Arquivo YAML de calibração não encontrado: {yaml_path}")

    dados = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    base_dir = Path(dados.get("path") or yaml_path.parent)
    entrada_train = Path(dados.get("train", "images/train"))
    dir_imagens = entrada_train if entrada_train.is_absolute() else (base_dir / entrada_train)

    if not dir_imagens.is_dir():
        raise FileNotFoundError(f"Diretório de imagens de calibração não encontrado: {dir_imagens}")

    extensoes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    imagens = sorted(
        (p for p in dir_imagens.iterdir() if p.is_file() and p.suffix.lower() in extensoes),
        key=lambda p: p.name.lower(),
    )
    if not imagens:
        raise ValueError(f"Nenhuma imagem encontrada no diretório de calibração: {dir_imagens}")
    return imagens


def _preprocessar_letterbox_onnx(imagem_bgr: Any, imgsz: int) -> Any:
    """
    Pré-processa uma imagem BGR com letterbox `(imgsz, imgsz)` (cinza 114), RGB,
    NCHW e normalização `[0, 1]` em float32 compatível com Ultralytics ONNX.
    """
    import cv2
    import numpy as np

    h, w = imagem_bgr.shape[:2]
    escala = min(imgsz / max(1, h), imgsz / max(1, w))
    novo_w = max(1, int(round(w * escala)))
    novo_h = max(1, int(round(h * escala)))
    redim = cv2.resize(imagem_bgr, (novo_w, novo_h), interpolation=cv2.INTER_LINEAR)

    pad_w = imgsz - novo_w
    pad_h = imgsz - novo_h
    esq = pad_w // 2
    dir_ = pad_w - esq
    topo = pad_h // 2
    baixo = pad_h - topo

    padded = cv2.copyMakeBorder(
        redim,
        topo,
        baixo,
        esq,
        dir_,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
    return np.expand_dims(tensor, axis=0)


def resolver_metodo_calibracao_onnx(metodo: str) -> str:
    """Normaliza e valida o método de calibração estática ONNX Runtime."""
    norm = str(metodo or "minmax").strip().lower()
    if norm not in METODOS_CALIBRACAO_ONNX:
        raise ValueError(
            f"Método de calibração inválido '{metodo}'. "
            f"Opções válidas: {', '.join(METODOS_CALIBRACAO_ONNX)}."
        )
    return norm


def quantizar_onnx_int8_seletivo(
    caminho_onnx_fp32: str | Path,
    caminho_saida_int8: str | Path,
    caminho_yaml_calibracao: str | Path,
    imgsz: int = 640,
    excluir_cabeca_detect: bool = True,
    per_channel: bool = False,
    metodo_calibracao: str = "minmax",
    max_imagens_calibracao: int | None = None,
) -> dict[str, Any]:
    """
    Aplica quantização estática QDQ INT8 via ONNX Runtime (`Conv`) excluindo os nós
    da cabeça final `Detect` (ex.: `/model.23/`) para evitar que coordenadas (0..640)
    e probabilidades pós-Sigmoid (0..1) compartilhem a mesma escala INT8 no Concat.
    """
    import gc
    import cv2
    import onnx
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quant_pre_process,
        quantize_static,
    )

    metodo_norm = resolver_metodo_calibracao_onnx(metodo_calibracao)
    mapa_metodos = {
        "minmax": CalibrationMethod.MinMax,
        "entropy": CalibrationMethod.Entropy,
        "percentile": CalibrationMethod.Percentile,
    }
    metodo_ort = mapa_metodos[metodo_norm]

    origem_fp32 = Path(caminho_onnx_fp32)
    destino_int8 = Path(caminho_saida_int8)
    imagens = carregar_imagens_calibracao_yaml(caminho_yaml_calibracao)
    if max_imagens_calibracao is not None:
        if isinstance(max_imagens_calibracao, bool) or int(max_imagens_calibracao) < 1:
            raise ValueError(
                f"max_imagens_calibracao inválido: {max_imagens_calibracao}. Informe inteiro >= 1."
            )
        imagens = imagens[: int(max_imagens_calibracao)]

    modelo_orig = onnx.load(str(origem_fp32))
    input_name = modelo_orig.graph.input[0].name if modelo_orig.graph.input else "images"

    class _LeitorCalibracao(CalibrationDataReader):
        def __init__(self, paths: list[Path], nome_entrada: str, tamanho: int) -> None:
            self.paths = paths
            self.nome_entrada = nome_entrada
            self.tamanho = tamanho
            self.start_index = 0
            self.end_index = len(paths)
            self.idx = 0

        def __len__(self) -> int:
            return len(self.paths)

        def set_range(self, start_index: int, end_index: int) -> None:
            self.start_index = max(0, int(start_index))
            self.end_index = min(len(self.paths), int(end_index))
            self.idx = self.start_index

        def get_next(self) -> dict[str, Any] | None:
            while self.idx < self.end_index and self.idx < len(self.paths):
                caminho_img = self.paths[self.idx]
                self.idx += 1
                img = cv2.imread(str(caminho_img))
                if img is None:
                    continue
                if self.idx % 50 == 0 or self.idx == len(self.paths):
                    print(
                        f"  [CALIBRAÇÃO] {self.idx}/{len(self.paths)} imagens processadas...",
                        flush=True,
                    )
                return {self.nome_entrada: _preprocessar_letterbox_onnx(img, self.tamanho)}
            if metodo_norm != "minmax":
                gc.collect()
            return None

    with tempfile.TemporaryDirectory() as tmp_dir:
        caminho_prep = Path(tmp_dir) / f"{origem_fp32.stem}_prep.onnx"
        quant_pre_process(str(origem_fp32), str(caminho_prep), skip_symbolic_shape=True)
        modelo_prep = onnx.load(str(caminho_prep))

        if excluir_cabeca_detect:
            prefixo, nos_excluidos = identificar_nos_cabeca_detect(modelo_prep)
        else:
            prefixo, nos_excluidos = None, []

        extra_opts = {"CalibStridedMinMax": 1}
        print(
            f"  [QUANT-SELETIVA] Quantizando Conv (QDQ INT8 | per_channel={bool(per_channel)} | "
            f"calibracao={metodo_norm} | stride=1) com {len(imagens)} imgs | "
            f"mantidos em FP32={len(nos_excluidos)} nós ({prefixo or 'nenhum'})...",
            flush=True,
        )
        leitor = _LeitorCalibracao(imagens, input_name, imgsz)
        quantize_static(
            model_input=str(caminho_prep),
            model_output=str(destino_int8),
            calibration_data_reader=leitor,
            quant_format=QuantFormat.QDQ,
            op_types_to_quantize=["Conv"],
            per_channel=bool(per_channel),
            nodes_to_exclude=nos_excluidos,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            calibrate_method=metodo_ort,
            extra_options=extra_opts,
        )

    modelo_quant = onnx.load(str(destino_int8))
    del modelo_quant.metadata_props[:]
    modelo_quant.metadata_props.extend(modelo_orig.metadata_props)
    onnx.save(modelo_quant, str(destino_int8))

    return {
        "metodo": "qdq_seletivo_conv_ort",
        "excluir_cabeca_detect": bool(excluir_cabeca_detect),
        "per_channel": bool(per_channel),
        "metodo_calibracao": metodo_norm,
        "calib_stride": 1,
        "streaming_calibracao": True,
        "prefixo_cabeca_excluida": prefixo,
        "nos_excluidos_count": len(nos_excluidos),
        "imagens_calibracao_usadas": len(imagens),
    }


def _mover_para_diretorio_saida(
    caminho_exportado: Path,
    pasta_destino: Path,
    nome_arquivo_destino: str | None = None,
) -> Path:
    """
    Move arquivo ou diretório exportado para `pasta_destino/<nome>`.
    """
    pasta_destino.mkdir(parents=True, exist_ok=True)
    destino = pasta_destino / (nome_arquivo_destino or caminho_exportado.name)
    if caminho_exportado.resolve() == destino.resolve():
        return destino

    if destino.exists():
        if destino.is_dir():
            shutil.rmtree(destino)
        else:
            destino.unlink()

    shutil.move(str(caminho_exportado), str(destino))
    return destino


def exportar_lote(
    formatos: Sequence[str],
    familias: Sequence[str] = FAMILIAS,
    models_dir: str | Path = "Models",
    output_dir: str | Path | None = None,
    preset: str | None = "M-N-M-M",
    tamanho: str | None = None,
    imgsz_por_familia: dict[str, int] | None = None,
    batch: int = 1,
    half: bool | None = None,
    int8: bool = False,
    data: str | Path | None = None,
    calibracao_dir: str | Path | None = None,
    precisao_por_familia: dict[str, str] | None = None,
    simplify: bool | None = None,
    dynamic: bool = False,
    opset: int | None = None,
    workspace: float | None = None,
    device: str | None = None,
    ocr_end2end: bool = False,
    excluir_cabeca_detect: bool = True,
    per_channel: bool = False,
    metodo_calibracao: str = "minmax",
    max_imagens_calibracao: int | None = None,
    padronizar_nomes: bool = False,
    dry_run: bool = False,
    metadados_json: str | Path | None = None,
) -> list[dict[str, Any]]:
    """
    Executa a preparação ou exportação em lote para os formatos e famílias escolhidos.
    """
    metodo_calibracao_norm = resolver_metodo_calibracao_onnx(metodo_calibracao)
    formatos_validados = [_validar_formato(fmt) for fmt in formatos]
    resolucoes = imgsz_por_familia or resolver_imgsz_por_familia()
    alvos = resolver_modelos_alvo(
        models_dir=models_dir,
        familias=familias,
        preset=preset,
        tamanho=tamanho,
    )
    mapa_precisoes = dict(precisao_por_familia or {})

    yolo_cls = None
    if not dry_run:
        if "engine" in formatos_validados:
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError(
                    "Exportação TensorRT (.engine) requer GPU NVIDIA + CUDA disponível. "
                    "Execute este comando diretamente na Jetson Orin Nano: "
                    "python scripts/exportar_modelos.py --formatos engine --device 0"
                )
        from ultralytics import YOLO

        yolo_cls = YOLO

    registros: list[dict[str, Any]] = []

    for familia, caminho_origem in alvos.items():
        imgsz = resolucoes[familia]
        precisao_override = mapa_precisoes.get(familia)
        if precisao_override == "int8":
            half_familia: bool | None = False
            int8_familia = True
        elif precisao_override == "fp16":
            half_familia = True
            int8_familia = False
        elif precisao_override == "fp32":
            half_familia = False
            int8_familia = False
        else:
            half_familia = half
            int8_familia = int8

        data_familia = data
        if int8_familia and data_familia is None and calibracao_dir is not None:
            data_familia = resolver_data_calibracao(familia, calibracao_dir)

        for fmt in formatos_validados:
            compat = validar_compatibilidade_end2end(
                familia=familia,
                formato=fmt,
                ocr_end2end=ocr_end2end,
            )
            args_export = montar_argumentos_exportacao(
                familia=familia,
                formato=fmt,
                imgsz=imgsz,
                batch=batch,
                half=half_familia,
                int8=int8_familia,
                data=data_familia,
                simplify=simplify,
                dynamic=dynamic,
                opset=opset,
                workspace=workspace,
                device=device,
                ocr_end2end=ocr_end2end,
            )

            for aviso in compat["avisos"]:
                print(f"[AVISO] ({familia}/{fmt}): {aviso}")

            if dry_run:
                if fmt == "onnx" and inferir_precisao(args_export) == "int8":
                    args_export["per_channel"] = bool(per_channel)
                    args_export["metodo_calibracao"] = metodo_calibracao_norm
                    if max_imagens_calibracao is not None:
                        args_export["max_imagens_calibracao"] = int(max_imagens_calibracao)
                registro = construir_registro_metadados(
                    familia=familia,
                    formato=fmt,
                    caminho_origem=caminho_origem,
                    caminho_exportado=None,
                    args_export=args_export,
                    compatibilidade_end2end=compat,
                    status="dry_run",
                )
                end2end_str = (
                    compat["end2end_export"]
                    if compat["end2end_export"] is not None
                    else "N/A"
                )
                print(
                    f"[DRY-RUN] {familia} ({caminho_origem}) -> {fmt.upper()} | "
                    f"imgsz={imgsz} | precisao={registro['precisao']} | "
                    f"end2end={end2end_str} | nms={args_export.get('nms', 'N/A')} | "
                    f"data={args_export.get('data', 'N/A')}"
                )
                registros.append(registro)
                continue

            if not caminho_origem.exists():
                raise FileNotFoundError(
                    f"Modelo de origem não encontrado para '{familia}': {caminho_origem}"
                )

            if inferir_precisao(args_export) == "int8" and not args_export.get("data"):
                raise ValueError(
                    f"Exportação INT8 de '{familia}' requer --data ou --calibracao-dir "
                    "para evitar calibração com dataset padrão incorreto."
                )

            modelo = yolo_cls(str(caminho_origem))
            end2end_checkpoint = getattr(modelo.model, "end2end", None)
            if familia in FAMILIAS_OCR and not isinstance(end2end_checkpoint, bool):
                print(
                    f"[AVISO] ({familia}): checkpoint não expôs atributo bool 'end2end' "
                    f"(valor={end2end_checkpoint!r})."
                )

            end2end_str = (
                compat["end2end_export"]
                if compat["end2end_export"] is not None
                else "N/A"
            )
            print(
                f"[EXPORTANDO] {familia} ({caminho_origem}) -> {fmt.upper()} | "
                f"imgsz={imgsz} | precisao={inferir_precisao(args_export)} | "
                f"end2end={end2end_str} | nms={args_export.get('nms', 'N/A')}"
            )
            info_seletiva: dict[str, Any] | None = None
            usar_seletiva_detect = (
                fmt == "onnx"
                and inferir_precisao(args_export) == "int8"
                and familia != "classification"
                and excluir_cabeca_detect
            )
            if usar_seletiva_detect:
                args_fp32 = {k: v for k, v in args_export.items() if k != "data"}
                args_fp32["quantize"] = None
                caminho_fp32 = Path(str(modelo.export(**args_fp32)))
                destino_int8 = caminho_fp32.with_name(f"{caminho_fp32.stem}_int8.onnx")
                info_seletiva = quantizar_onnx_int8_seletivo(
                    caminho_onnx_fp32=caminho_fp32,
                    caminho_saida_int8=destino_int8,
                    caminho_yaml_calibracao=args_export["data"],
                    imgsz=imgsz,
                    excluir_cabeca_detect=True,
                    per_channel=per_channel,
                    metodo_calibracao=metodo_calibracao_norm,
                    max_imagens_calibracao=max_imagens_calibracao,
                )
                caminho_fp32.unlink(missing_ok=True)
                resultado_export = destino_int8
            else:
                resultado_export = Path(str(modelo.export(**args_export)))

            if fmt == "onnx" and resultado_export.is_file():
                _garantir_metadados_onnx(
                    resultado_export,
                    modelo_yolo=modelo,
                    imgsz=imgsz,
                    batch=batch,
                    end2end_efetivo=compat["end2end_export"],
                )

            if output_dir is not None:
                destino_pasta = Path(output_dir) / caminho_origem.parent.name
                nome_dest = f"{familia}.{fmt}" if (padronizar_nomes and fmt in {"onnx", "engine"}) else None
                resultado_export = _mover_para_diretorio_saida(
                    resultado_export,
                    destino_pasta,
                    nome_arquivo_destino=nome_dest,
                )

            inspecao = inspecionar_artefato_onnx(resultado_export) if fmt == "onnx" else None
            if inspecao is not None and info_seletiva is not None:
                inspecao["quantizacao_seletiva"] = info_seletiva

            registro = construir_registro_metadados(
                familia=familia,
                formato=fmt,
                caminho_origem=caminho_origem,
                caminho_exportado=resultado_export,
                args_export=args_export,
                compatibilidade_end2end=compat,
                status="exportado",
                end2end_checkpoint=end2end_checkpoint,
                inspecao_quantizacao=inspecao,
            )
            info_q = ""
            if inspecao is not None:
                info_q = (
                    f" | QDQ={inspecao['nos_quantizacao']['total']} "
                    f"| dtypes={inspecao['inicializadores_por_dtype']}"
                )
            print(
                f"[OK] {resultado_export} ({registro['tamanho_mb']} MiB | "
                f"precisao={registro['precisao']}{info_q})"
            )
            registros.append(registro)

    destino_json: Path | None = None
    if metadados_json is not None:
        destino_json = Path(metadados_json)
    elif not dry_run:
        base_meta = Path(output_dir) if output_dir is not None else Path(models_dir) / "V26"
        destino_json = base_meta / f"metadados_exportacao_{'_'.join(formatos_validados)}.json"

    if destino_json is not None:
        destino_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "gerado_em": datetime.now(timezone.utc).isoformat(),
            "total_registros": len(registros),
            "registros": registros,
        }
        destino_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[METADADOS] Salvo em: {destino_json}")

    return registros


def criar_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Exporta modelos YOLO26 do ANPRPipeline (.pt) para ONNX, NCNN (RPi 5) "
            "e TensorRT (Jetson Orin Nano) com checagem de end2end."
        )
    )
    parser.add_argument(
        "--formatos",
        "--formato",
        dest="formatos",
        nargs="+",
        choices=FORMATOS_SUPORTADOS,
        default=["onnx"],
        help="Formatos de destino (padrão: onnx).",
    )
    parser.add_argument(
        "--familias",
        nargs="+",
        choices=FAMILIAS,
        default=list(FAMILIAS),
        help="Famílias do pipeline a exportar (padrão: todas as 4).",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS.keys()),
        default="M-N-M-M",
        help="Preset de tamanhos por família (padrão: M-N-M-M).",
    )
    parser.add_argument(
        "--tamanho",
        choices=sorted(TAMANHOS_MAPA.keys()),
        default=None,
        help="Sobrescreve o preset aplicando um único tamanho (N/S/M/L/X) às famílias.",
    )
    parser.add_argument(
        "--models-dir",
        default="Models",
        help="Diretório raiz dos pesos .pt (padrão: Models).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Diretório opcional de destino para organizar os artefatos exportados.",
    )
    parser.add_argument(
        "--imgsz-detection",
        type=int,
        default=IMGSZ_PADRAO["detection"],
        help=f"Resolução de entrada para detection (padrão: {IMGSZ_PADRAO['detection']}).",
    )
    parser.add_argument(
        "--imgsz-classification",
        type=int,
        default=IMGSZ_PADRAO["classification"],
        help=f"Resolução de entrada para classification (padrão: {IMGSZ_PADRAO['classification']}).",
    )
    parser.add_argument(
        "--imgsz-mercosur",
        type=int,
        default=IMGSZ_PADRAO["mercosur"],
        help=f"Resolução de entrada para mercosur (padrão: {IMGSZ_PADRAO['mercosur']}).",
    )
    parser.add_argument(
        "--imgsz-renavam",
        type=int,
        default=IMGSZ_PADRAO["renavam"],
        help=f"Resolução de entrada para renavam (padrão: {IMGSZ_PADRAO['renavam']}).",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=1,
        help="Batch size estático da exportação (padrão: 1).",
    )

    grupo_precisao = parser.add_mutually_exclusive_group()
    grupo_precisao.add_argument(
        "--half",
        action="store_true",
        default=None,
        help="Força FP16 (padrão automático em --formatos engine).",
    )
    grupo_precisao.add_argument(
        "--no-half",
        dest="no_half",
        action="store_true",
        help="Força FP32 mesmo em --formatos engine.",
    )
    grupo_precisao.add_argument(
        "--int8",
        action="store_true",
        help="Habilita quantização INT8 (requer --data na calibragem PTQ).",
    )

    parser.add_argument(
        "--data",
        default=None,
        help="Caminho único para YAML/diretório de calibração usado em exportações --int8.",
    )
    parser.add_argument(
        "--calibracao-dir",
        default=None,
        help=(
            "Diretório base gerado pelo C3-01 (ex.: Dataset/Quantizacao/calibracao) para "
            "resolver automaticamente o conjunto PTQ de cada família."
        ),
    )
    parser.add_argument(
        "--precisao-por-familia",
        nargs="+",
        default=None,
        help=(
            "Sobrepõe precisão por família no formato familia=precisao "
            "(ex.: detection=int8 classification=fp16 mercosur=fp16 renavam=fp16)."
        ),
    )
    parser.add_argument(
        "--padronizar-nomes",
        action="store_true",
        help="Com --output-dir, renomeia artefatos (ex.: detection_int8.onnx -> detection.onnx).",
    )
    parser.add_argument(
        "--dynamic",
        action="store_true",
        help="Habilita eixos dinâmicos (padrão: False, shape estático).",
    )
    parser.add_argument(
        "--no-simplify",
        action="store_true",
        help="Desativa simplify=True na exportação ONNX.",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=None,
        help="Versão opcional do opset ONNX.",
    )
    parser.add_argument(
        "--workspace",
        type=float,
        default=None,
        help="Workspace máximo em GiB para build TensorRT (.engine).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Dispositivo de exportação Ultralytics (ex.: cpu, 0).",
    )
    parser.add_argument(
        "--ocr-end2end",
        action="store_true",
        help=(
            "NÃO RECOMENDADO: exporta OCR (mercosur/renavam) mantendo end2end=True "
            "(desativa o controle iou=0.25 no pipeline em ONNX/TensorRT)."
        ),
    )
    parser.add_argument(
        "--quantizar-cabeca-detect",
        action="store_true",
        help=(
            "Desativa a preservação automática da cabeça Detect em FP32 na quantização ONNX INT8 "
            "(volta ao helper padrão do Ultralytics, sujeito a cls_max=0.0)."
        ),
    )
    parser.add_argument(
        "--per-channel",
        action="store_true",
        help="Ativa quantização per-channel nos pesos Conv da quantização ONNX INT8 seletiva.",
    )
    parser.add_argument(
        "--metodo-calibracao",
        choices=METODOS_CALIBRACAO_ONNX,
        default="minmax",
        help="Algoritmo de calibração estática no ONNX Runtime INT8 seletivo (padrão: minmax).",
    )
    parser.add_argument(
        "--max-imagens-calibracao",
        type=int,
        default=None,
        help="Limite opcional de imagens do YAML usadas na calibração INT8 seletiva.",
    )
    parser.add_argument(
        "--metadados-json",
        default=None,
        help="Caminho para salvar o JSON com metadados dos modelos exportados.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simula argumentos, valida compatibilidade end2end e não executa YOLO.export().",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = criar_parser()
    args = parser.parse_args(argv)

    if args.no_half:
        half_opt: bool | None = False
    elif args.half:
        half_opt = True
    else:
        half_opt = None

    resolucoes = resolver_imgsz_por_familia(
        imgsz_detection=args.imgsz_detection,
        imgsz_classification=args.imgsz_classification,
        imgsz_mercosur=args.imgsz_mercosur,
        imgsz_renavam=args.imgsz_renavam,
    )

    try:
        precisao_por_familia = parsear_precisao_por_familia(args.precisao_por_familia)
        exportar_lote(
            formatos=args.formatos,
            familias=args.familias,
            models_dir=args.models_dir,
            output_dir=args.output_dir,
            preset=args.preset,
            tamanho=args.tamanho,
            imgsz_por_familia=resolucoes,
            batch=args.batch,
            half=half_opt,
            int8=args.int8,
            data=args.data,
            calibracao_dir=args.calibracao_dir,
            precisao_por_familia=precisao_por_familia,
            simplify=False if args.no_simplify else None,
            dynamic=args.dynamic,
            opset=args.opset,
            workspace=args.workspace,
            device=args.device,
            ocr_end2end=args.ocr_end2end,
            excluir_cabeca_detect=not args.quantizar_cabeca_detect,
            per_channel=args.per_channel,
            metodo_calibracao=args.metodo_calibracao,
            max_imagens_calibracao=args.max_imagens_calibracao,
            padronizar_nomes=args.padronizar_nomes,
            dry_run=args.dry_run,
            metadados_json=args.metadados_json,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"[ERRO] {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
