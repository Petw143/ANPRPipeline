import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.exportar_modelos import (
    calcular_tamanho_mb,
    main as cli_main,
    montar_argumentos_exportacao,
    resolver_modelos_alvo,
    validar_compatibilidade_end2end,
)


class ExportarModelosTests(unittest.TestCase):
    def test_resolver_modelos_preset_padrao_e_tamanho_unico(self):
        alvos_preset = resolver_modelos_alvo(models_dir="Models", preset="M-N-M-M")
        self.assertEqual(
            alvos_preset,
            {
                "detection": Path("Models/V26/V26Medium/detection.pt"),
                "classification": Path("Models/V26/V26Nano/classification.pt"),
                "mercosur": Path("Models/V26/V26Medium/mercosur.pt"),
                "renavam": Path("Models/V26/V26Medium/renavam.pt"),
            },
        )

        alvos_unico = resolver_modelos_alvo(models_dir="Base", tamanho="s")
        self.assertEqual(
            alvos_unico,
            {
                "detection": Path("Base/V26/V26Small/detection.pt"),
                "classification": Path("Base/V26/V26Small/classification.pt"),
                "mercosur": Path("Base/V26/V26Small/mercosur.pt"),
                "renavam": Path("Base/V26/V26Small/renavam.pt"),
            },
        )

    def test_argumentos_onnx_ocr_preservam_end2end_false_e_shape_estatico(self):
        for familia in ("mercosur", "renavam"):
            args = montar_argumentos_exportacao(
                familia=familia,
                formato="onnx",
                imgsz=640,
            )
            self.assertEqual(
                args,
                {
                    "format": "onnx",
                    "imgsz": 640,
                    "batch": 1,
                    "dynamic": False,
                    "half": False,
                    "int8": False,
                    "simplify": True,
                    "end2end": False,
                    "nms": False,
                },
            )

    def test_argumentos_onnx_detection_e_classification(self):
        args_det = montar_argumentos_exportacao(
            familia="detection",
            formato="onnx",
            imgsz=640,
        )
        self.assertTrue(args_det["end2end"])
        self.assertFalse(args_det["nms"])
        self.assertTrue(args_det["simplify"])

        args_cls = montar_argumentos_exportacao(
            familia="classification",
            formato="onnx",
            imgsz=320,
        )
        self.assertEqual(args_cls["imgsz"], 320)
        self.assertNotIn("end2end", args_cls)
        self.assertNotIn("nms", args_cls)

    def test_argumentos_ncnn_e_tensorrt_defaults(self):
        args_ncnn_det = montar_argumentos_exportacao(
            familia="detection",
            formato="ncnn",
            imgsz=640,
        )
        self.assertEqual(args_ncnn_det["format"], "ncnn")
        self.assertFalse(args_ncnn_det["half"])
        self.assertFalse(args_ncnn_det["end2end"])
        self.assertFalse(args_ncnn_det["nms"])
        self.assertNotIn("simplify", args_ncnn_det)

        args_trt_det = montar_argumentos_exportacao(
            familia="detection",
            formato="engine",
            imgsz=640,
        )
        self.assertTrue(args_trt_det["half"])
        self.assertTrue(args_trt_det["end2end"])

        args_trt_ocr = montar_argumentos_exportacao(
            familia="mercosur",
            formato="engine",
            imgsz=640,
        )
        self.assertTrue(args_trt_ocr["half"])
        self.assertFalse(args_trt_ocr["end2end"])
        self.assertFalse(args_trt_ocr["nms"])

        args_trt_fp32 = montar_argumentos_exportacao(
            familia="mercosur",
            formato="engine",
            imgsz=640,
            half=False,
        )
        self.assertFalse(args_trt_fp32["half"])

        with self.assertRaises(ValueError):
            montar_argumentos_exportacao(
                familia="mercosur",
                formato="engine",
                imgsz=640,
                half=True,
                int8=True,
            )

    def test_validar_compatibilidade_end2end_alertas(self):
        ok_onnx = validar_compatibilidade_end2end("mercosur", "onnx", ocr_end2end=False)
        self.assertTrue(ok_onnx["compativel_pipeline_ocr"])
        self.assertFalse(ok_onnx["end2end_export"])
        self.assertEqual(ok_onnx["avisos"], [])

        incomp_trt = validar_compatibilidade_end2end("renavam", "engine", ocr_end2end=True)
        self.assertFalse(incomp_trt["compativel_pipeline_ocr"])
        self.assertTrue(incomp_trt["end2end_export"])
        self.assertTrue(any("CRÍTICO" in aviso for aviso in incomp_trt["avisos"]))

        ncnn_det = validar_compatibilidade_end2end("detection", "ncnn")
        self.assertFalse(ncnn_det["end2end_export"])
        self.assertTrue(ncnn_det["compativel_pipeline_ocr"])
        self.assertTrue(any("topk" in aviso for aviso in ncnn_det["avisos"]))

    def test_calcular_tamanho_mb_arquivo_e_diretorio_ncnn(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            arquivo = base / "modelo.onnx"
            arquivo.write_bytes(b"a" * (1024 * 1024))
            self.assertEqual(calcular_tamanho_mb(arquivo), 1.0)

            pasta_ncnn = base / "modelo_ncnn_model"
            pasta_ncnn.mkdir()
            (pasta_ncnn / "model.ncnn.param").write_bytes(b"b" * (512 * 1024))
            (pasta_ncnn / "model.ncnn.bin").write_bytes(b"c" * (1024 * 1024))
            self.assertEqual(calcular_tamanho_mb(pasta_ncnn), 1.5)
            self.assertIsNone(calcular_tamanho_mb(base / "nao_existe.pt"))

    def test_cli_dry_run_gera_metadados_json_sem_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            meta_path = Path(tmp) / "metadados.json"
            codigo = cli_main(
                [
                    "--formatos",
                    "onnx",
                    "ncnn",
                    "engine",
                    "--models-dir",
                    str(Path(tmp) / "ModelsFicticio"),
                    "--dry-run",
                    "--metadados-json",
                    str(meta_path),
                ]
            )
            self.assertEqual(codigo, 0)
            self.assertTrue(meta_path.exists())

            payload = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["total_registros"], 12)
            registros = payload["registros"]
            self.assertEqual(len(registros), 12)

            for reg in registros:
                self.assertEqual(reg["status"], "dry_run")
                self.assertTrue(reg["compatibilidade_end2end"]["compativel_pipeline_ocr"])
                if reg["familia"] == "classification":
                    self.assertEqual(reg["imgsz"], 320)
                else:
                    self.assertEqual(reg["imgsz"], 640)
                if reg["formato"] == "engine":
                    self.assertEqual(reg["precisao"], "fp16")
                else:
                    self.assertEqual(reg["precisao"], "fp32")


if __name__ == "__main__":
    unittest.main()
