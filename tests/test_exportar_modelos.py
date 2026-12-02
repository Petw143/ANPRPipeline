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
    carregar_imagens_calibracao_yaml,
    identificar_nos_cabeca_detect,
    inspecionar_artefato_onnx,
    main as cli_main,
    montar_argumentos_exportacao,
    parsear_precisao_por_familia,
    resolver_data_calibracao,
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

    def test_resolver_data_calibracao_detect_e_classify(self):
        base = Path("Dataset/Quantizacao/calibracao")
        self.assertEqual(
            resolver_data_calibracao("detection", base),
            base / "calibracao_detection.yaml",
        )
        self.assertEqual(
            resolver_data_calibracao("mercosur", base),
            base / "calibracao_mercosur.yaml",
        )
        self.assertEqual(
            resolver_data_calibracao("renavam", base),
            base / "calibracao_renavam.yaml",
        )
        self.assertEqual(
            resolver_data_calibracao("classification", base),
            base / "classification",
        )

    def test_parsear_precisao_por_familia_valido_e_invalido(self):
        parsed = parsear_precisao_por_familia(
            ["detection=INT8", "classification=fp16", "mercosur=fp32"]
        )
        self.assertEqual(
            parsed,
            {"detection": "int8", "classification": "fp16", "mercosur": "fp32"},
        )
        with self.assertRaises(ValueError):
            parsear_precisao_por_familia(["detection:int8"])
        with self.assertRaises(ValueError):
            parsear_precisao_por_familia(["detection=fp8"])

    def test_argumentos_int8_com_data_e_ocr_end2end_false(self):
        for fmt in ("onnx", "engine"):
            args = montar_argumentos_exportacao(
                familia="mercosur",
                formato=fmt,
                imgsz=640,
                int8=True,
                data="Dataset/Quantizacao/calibracao/calibracao_mercosur.yaml",
            )
            self.assertTrue(args["int8"])
            self.assertFalse(args["half"])
            self.assertFalse(args["end2end"])
            self.assertFalse(args["nms"])
            self.assertEqual(
                args["data"],
                "Dataset/Quantizacao/calibracao/calibracao_mercosur.yaml",
            )

    def test_inspecionar_artefato_onnx_sintetico(self):
        import onnx
        from onnx import TensorProto, helper

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # 1) Grafo FP32 simples
            x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 8, 8])
            y = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 3, 8, 8])
            no_id = helper.make_node("Identity", ["images"], ["output0"])
            grafo_fp32 = helper.make_graph([no_id], "g_fp32", [x], [y])
            modelo_fp32 = helper.make_model(grafo_fp32)
            p_fp32 = base / "fp32.onnx"
            onnx.save(modelo_fp32, str(p_fp32))

            info_fp32 = inspecionar_artefato_onnx(p_fp32)
            self.assertFalse(info_fp32["quantizado_int8"])
            self.assertFalse(info_fp32["convertido_fp16"])
            self.assertEqual(info_fp32["nos_quantizacao"]["total"], 0)

            # 2) Grafo INT8 com QuantizeLinear + inicializador INT8 + metadata end2end=False
            init_scale = helper.make_tensor("scale", TensorProto.FLOAT, [], [0.1])
            init_zp = helper.make_tensor("zp", TensorProto.INT8, [], [0])
            no_q = helper.make_node(
                "QuantizeLinear",
                ["images", "scale", "zp"],
                ["q_out"],
            )
            grafo_int8 = helper.make_graph(
                [no_q],
                "g_int8",
                [x],
                [helper.make_tensor_value_info("q_out", TensorProto.INT8, [1, 3, 8, 8])],
                initializer=[init_scale, init_zp],
            )
            modelo_int8 = helper.make_model(grafo_int8)
            for chave, valor in (("end2end", "False"), ("task", "detect"), ("names", "{0: 'A'}")):
                meta = modelo_int8.metadata_props.add()
                meta.key = chave
                meta.value = valor
            p_int8 = base / "int8.onnx"
            onnx.save(modelo_int8, str(p_int8))

            info_int8 = inspecionar_artefato_onnx(p_int8)
            self.assertTrue(info_int8["quantizado_int8"])
            self.assertEqual(info_int8["nos_quantizacao"]["total"], 1)
            self.assertEqual(info_int8["nos_quantizacao"]["por_op"]["QuantizeLinear"], 1)
            self.assertEqual(info_int8["inicializadores_por_dtype"]["INT8"], 1)
            self.assertEqual(info_int8["metadata_props"]["end2end"], "False")
            self.assertTrue(info_int8["possui_names_embutido"])

    def test_cli_dry_run_precisao_mista_e_calibracao_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            meta_path = Path(tmp) / "misto.json"
            codigo = cli_main(
                [
                    "--formatos",
                    "onnx",
                    "engine",
                    "--calibracao-dir",
                    "Dataset/Quantizacao/calibracao",
                    "--precisao-por-familia",
                    "detection=int8",
                    "classification=fp16",
                    "mercosur=fp16",
                    "renavam=fp16",
                    "--dry-run",
                    "--metadados-json",
                    str(meta_path),
                ]
            )
            self.assertEqual(codigo, 0)
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["total_registros"], 8)
            por_fam_fmt = {(r["familia"], r["formato"]): r for r in payload["registros"]}
            self.assertEqual(por_fam_fmt[("detection", "onnx")]["precisao"], "int8")
            self.assertEqual(
                por_fam_fmt[("detection", "onnx")]["argumentos_exportacao"]["data"],
                "Dataset/Quantizacao/calibracao/calibracao_detection.yaml",
            )
            self.assertEqual(por_fam_fmt[("mercosur", "engine")]["precisao"], "fp16")
            self.assertFalse(por_fam_fmt[("mercosur", "engine")]["argumentos_exportacao"]["end2end"])

    def test_identificar_nos_cabeca_detect(self):
        from onnx import TensorProto, helper

        x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 8, 8])
        y = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 3, 8, 8])
        n0 = helper.make_node("Identity", ["images"], ["t0"], name="/model.0/Conv")
        n1 = helper.make_node("Identity", ["t0"], ["t1"], name="/model.10/Conv")
        n2 = helper.make_node("Identity", ["t1"], ["t2"], name="/model.23/Conv")
        n3 = helper.make_node("Identity", ["t2"], ["t3"], name="/model.23/Sigmoid")
        n4 = helper.make_node("Identity", ["t3"], ["output0"], name="/model.23/Concat_3")
        modelo = helper.make_model(helper.make_graph([n0, n1, n2, n3, n4], "g_head", [x], [y]))

        prefixo, nos = identificar_nos_cabeca_detect(modelo)
        self.assertEqual(prefixo, "/model.23/")
        self.assertEqual(
            nos,
            ["/model.23/Conv", "/model.23/Sigmoid", "/model.23/Concat_3"],
        )

    def test_carregar_imagens_calibracao_yaml(self):
        import yaml

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            imgs_dir = base / "images" / "train"
            imgs_dir.mkdir(parents=True)
            (imgs_dir / "b.jpg").write_bytes(b"b")
            (imgs_dir / "a.png").write_bytes(b"a")
            (imgs_dir / "ignore.txt").write_text("x", encoding="utf-8")

            yaml_path = base / "cal.yaml"
            yaml_path.write_text(
                yaml.safe_dump({"path": str(base), "train": "images/train"}),
                encoding="utf-8",
            )

            encontradas = carregar_imagens_calibracao_yaml(yaml_path)
            self.assertEqual([p.name for p in encontradas], ["a.png", "b.jpg"])


if __name__ == "__main__":
    unittest.main()
