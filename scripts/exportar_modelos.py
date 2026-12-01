"""
Script CLI reprodutível para exportar os modelos YOLO26 do ANPRPipeline
para ONNX, NCNN (Raspberry Pi 5 / ARM NEON) e TensorRT (Jetson Orin Nano).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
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

    args: dict[str, Any] = {
        "format": fmt,
        "imgsz": int(imgsz),
        "batch": int(batch),
        "dynamic": bool(dynamic),
        "half": half_efetivo,
        "int8": bool(int8),
    }

    if fmt == "onnx":
        args["simplify"] = True if simplify is None else bool(simplify)
        if opset is not None:
            args["opset"] = int(opset)

    if fmt == "engine" and workspace is not None:
        args["workspace"] = float(workspace)

    if bool(int8) and data is not None:
        args["data"] = str(data)

    if device is not None:
        args["device"] = str(device)

    if familia != "classification":
        compat = validar_compatibilidade_end2end(
            familia=familia,
            formato=fmt,
            ocr_end2end=ocr_end2end,
        )
        args["end2end"] = compat["end2end_export"]
        # Mantém NMS externo para que o OCR preserve iou=0.25 sem congelar no grafo
        args["nms"] = False

    return args


def inferir_precisao(args_export: dict[str, Any]) -> str:
    """
    Retorna a precisão efetiva (`int8`, `fp16` ou `fp32`) a partir dos argumentos.
    """
    if args_export.get("int8"):
        return "int8"
    if args_export.get("half"):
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
) -> dict[str, Any]:
    """
    Constrói o registro estruturado de metadados para um artefato exportado.
    """
    return {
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


def _mover_para_diretorio_saida(
    caminho_exportado: Path,
    pasta_destino: Path,
) -> Path:
    """
    Move arquivo ou diretório exportado para `pasta_destino/<nome>`.
    """
    pasta_destino.mkdir(parents=True, exist_ok=True)
    destino = pasta_destino / caminho_exportado.name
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
    simplify: bool | None = None,
    dynamic: bool = False,
    opset: int | None = None,
    workspace: float | None = None,
    device: str | None = None,
    ocr_end2end: bool = False,
    dry_run: bool = False,
    metadados_json: str | Path | None = None,
) -> list[dict[str, Any]]:
    """
    Executa a preparação ou exportação em lote para os formatos e famílias escolhidos.
    """
    formatos_validados = [_validar_formato(fmt) for fmt in formatos]
    resolucoes = imgsz_por_familia or resolver_imgsz_por_familia()
    alvos = resolver_modelos_alvo(
        models_dir=models_dir,
        familias=familias,
        preset=preset,
        tamanho=tamanho,
    )

    yolo_cls = None
    if not dry_run:
        from ultralytics import YOLO

        yolo_cls = YOLO

    registros: list[dict[str, Any]] = []

    for familia, caminho_origem in alvos.items():
        imgsz = resolucoes[familia]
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
                half=half,
                int8=int8,
                data=data,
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
                registro = construir_registro_metadados(
                    familia=familia,
                    formato=fmt,
                    caminho_origem=caminho_origem,
                    caminho_exportado=None,
                    args_export=args_export,
                    compatibilidade_end2end=compat,
                    status="dry_run",
                )
                print(
                    f"[DRY-RUN] {familia} ({caminho_origem}) -> {fmt.upper()} | "
                    f"imgsz={imgsz} | precisao={registro['precisao']} | "
                    f"end2end={args_export.get('end2end', 'N/A')}"
                )
                registros.append(registro)
                continue

            if not caminho_origem.exists():
                raise FileNotFoundError(
                    f"Modelo de origem não encontrado para '{familia}': {caminho_origem}"
                )

            modelo = yolo_cls(str(caminho_origem))
            end2end_checkpoint = getattr(modelo.model, "end2end", None)
            if familia in FAMILIAS_OCR and not isinstance(end2end_checkpoint, bool):
                print(
                    f"[AVISO] ({familia}): checkpoint não expôs atributo bool 'end2end' "
                    f"(valor={end2end_checkpoint!r})."
                )

            print(
                f"[EXPORTANDO] {familia} ({caminho_origem}) -> {fmt.upper()} | "
                f"imgsz={imgsz} | precisao={inferir_precisao(args_export)} | "
                f"end2end={args_export.get('end2end', 'N/A')}"
            )
            resultado_export = Path(str(modelo.export(**args_export)))

            if output_dir is not None:
                destino_pasta = Path(output_dir) / caminho_origem.parent.name
                resultado_export = _mover_para_diretorio_saida(resultado_export, destino_pasta)

            registro = construir_registro_metadados(
                familia=familia,
                formato=fmt,
                caminho_origem=caminho_origem,
                caminho_exportado=resultado_export,
                args_export=args_export,
                compatibilidade_end2end=compat,
                status="exportado",
                end2end_checkpoint=end2end_checkpoint,
            )
            print(
                f"[OK] {resultado_export} ({registro['tamanho_mb']} MiB | "
                f"precisao={registro['precisao']})"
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
        help="Caminho para YAML de calibração usado em exportações --int8.",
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
            simplify=False if args.no_simplify else None,
            dynamic=args.dynamic,
            opset=args.opset,
            workspace=args.workspace,
            device=args.device,
            ocr_end2end=args.ocr_end2end,
            dry_run=args.dry_run,
            metadados_json=args.metadados_json,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"[ERRO] {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
