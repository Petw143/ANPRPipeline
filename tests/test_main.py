"""Testes unitários para helpers e fluxo em lote de main.py (sem depender de Models/)."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import main
import pipeline


class MainHelpersTests(unittest.TestCase):
    def test_comparar_placa_com_rotulo(self):
        self.assertTrue(main.comparar_placa_com_rotulo(" riz0d33 ", {"placa": "RIZ0D33", "modelo": "mercosul"}))
        self.assertTrue(main.comparar_placa_com_rotulo("FHH7F08", {"placa": ["FWA6B37", "FHH7F08"]}))
        self.assertFalse(main.comparar_placa_com_rotulo("XXX0000", {"placa": ["FWA6B37", "FHH7F08"]}))
        self.assertTrue(main.comparar_placa_com_rotulo("ABC1234", "ABC1234"))
        self.assertFalse(main.comparar_placa_com_rotulo("ABC1234", None))
        self.assertFalse(main.comparar_placa_com_rotulo("ABC1234", False))

    def test_modelo_do_rotulo_suporta_string_e_lista(self):
        rot_121 = {"placa": ["FWA6B37", "FHH7F08"], "modelo": ["mercosul", "mercosul"]}
        self.assertEqual(main._extrair_modelo_do_rotulo(rot_121), ["mercosul", "mercosul"])
        self.assertEqual(main._formatar_modelo(["mercosul", "mercosul"]), "mercosul")
        self.assertTrue(main.comparar_modelo_com_rotulo("mercosul", rot_121))
        self.assertFalse(main.comparar_modelo_com_rotulo("antigo", rot_121))

        self.assertTrue(main.comparar_modelo_com_rotulo("ANTIGO", {"placa": "LRH4994", "modelo": "antigo"}))
        self.assertIsNone(main.comparar_modelo_com_rotulo("mercosul", None))
        self.assertEqual(main._formatar_modelo(None), "não informado")


class ProcessarDiretorioTesteMockTests(unittest.TestCase):
    def test_lote_com_todas_falhas_nao_dispara_zero_division(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "1.jpg"
            cv2.imwrite(str(img_path), np.zeros((40, 80, 3), dtype=np.uint8))
            rotulos_path = Path(tmp) / "rotulos.json"
            rotulos_path.write_text(json.dumps({"1.jpg": {"placa": "ABC1234", "modelo": "antigo"}}), encoding="utf-8")

            with patch("main.processar_placa", side_effect=ValueError("sem deteccao")):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    resultados = main.processar_diretorio_teste(
                        diretorio_test=tmp,
                        caminho_rotulos=str(rotulos_path),
                        gerar_arquivo_resultados=False,
                    )

            self.assertEqual(len(resultados), 1)
            self.assertEqual(resultados[0]["status"], "erro_deteccao")
            self.assertIn("0 (0.0% dos sucessos)", buf.getvalue())

    def test_lote_com_correcao_regex_e_metricas(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "20.jpg"
            cv2.imwrite(str(img_path), np.zeros((40, 80, 3), dtype=np.uint8))
            rotulos_path = Path(tmp) / "rotulos.json"
            rotulos_path.write_text(json.dumps({"20.jpg": {"placa": "APO9911", "modelo": "antigo"}}), encoding="utf-8")

            retorno_mock = {
                "placa": "APO9911",
                "placa_bruta": "AP09911",
                "tipo": "antigo",
                "valida": True,
                "metodo_classificacao": "modelo",
                "confianca": {
                    "deteccao_placa": 0.95,
                    "classificacao": 0.98,
                    "caracteres_media": 0.91,
                },
            }

            with patch("main.processar_placa", return_value=retorno_mock):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    resultados = main.processar_diretorio_teste(
                        diretorio_test=tmp,
                        caminho_rotulos=str(rotulos_path),
                        gerar_arquivo_resultados=False,
                    )

            self.assertEqual(len(resultados), 1)
            item = resultados[0]
            self.assertEqual(item["status"], "sucesso")
            self.assertTrue(item["acerto_ocr"])
            self.assertTrue(item["comparacao_modelo"])
            self.assertTrue(item["passou_somente_por_regex"])
            self.assertIn("Placa bruta (OCR): AP09911", buf.getvalue())

    def test_processar_diretorio_teste_repassa_formato_device_e_modo_embarcado(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "1.jpg"
            cv2.imwrite(str(img_path), np.zeros((40, 80, 3), dtype=np.uint8))
            rotulos_path = Path(tmp) / "rotulos.json"
            rotulos_path.write_text(json.dumps({"1.jpg": {"placa": "RIZ0D33", "modelo": "mercosul"}}), encoding="utf-8")

            chamadas = []

            def fake_processar(caminho, **kwargs):
                chamadas.append(kwargs)
                return {
                    "placa": "RIZ0D33",
                    "placa_bruta": "RIZ0D33",
                    "tipo": "mercosul",
                    "valida": True,
                    "metodo_classificacao": "modelo",
                    "confianca": {
                        "deteccao_placa": 0.95,
                        "classificacao": 0.99,
                        "caracteres_media": 0.92,
                    },
                }

            with patch("main.processar_placa", side_effect=fake_processar):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    resultados = main.processar_diretorio_teste(
                        diretorio_test=tmp,
                        caminho_rotulos=str(rotulos_path),
                        formato_modelo="engine",
                        device="0",
                        modo_embarcado=True,
                    )

            self.assertEqual(len(resultados), 1)
            self.assertEqual(chamadas[0]["formato_modelo"], "engine")
            self.assertEqual(chamadas[0]["device"], "0")
            self.assertTrue(chamadas[0]["modo_embarcado"])
            self.assertFalse(chamadas[0]["salvar_crop"])
            self.assertIn("Tempo total:", buf.getvalue())

    def test_cli_main_lote_repassa_argumentos(self):
        with patch("main.processar_diretorio_teste", return_value=[]) as mock_lote:
            codigo = main.main(
                ["--lote", "--formato", "onnx", "--device", "cpu", "--modo-embarcado", "--limite", "5"]
            )

        self.assertEqual(codigo, 0)
        mock_lote.assert_called_once_with(
            diretorio_test="Dataset/Test",
            caminho_rotulos="./Dataset/dataset_rotulos.json",
            limite=5,
            debug_preprocessamento=False,
            usar_classificacao_cor=False,
            gerar_arquivo_resultados=False,
            formato_modelo="onnx",
            device="cpu",
            modo_embarcado=True,
            imgsz_deteccao=640,
            imgsz_classificacao=320,
            imgsz_ocr=640,
        )

    def test_cli_main_repassa_resolucoes_customizadas(self):
        with patch("main.processar_diretorio_teste", return_value=[]) as mock_lote:
            codigo = main.main(
                [
                    "--lote",
                    "--imgsz-deteccao",
                    "512",
                    "--imgsz-classificacao",
                    "224",
                    "--imgsz-ocr",
                    "416",
                ]
            )

        self.assertEqual(codigo, 0)
        mock_lote.assert_called_once_with(
            diretorio_test="Dataset/Test",
            caminho_rotulos="./Dataset/dataset_rotulos.json",
            limite=None,
            debug_preprocessamento=False,
            usar_classificacao_cor=False,
            gerar_arquivo_resultados=False,
            formato_modelo=None,
            device=None,
            modo_embarcado=False,
            imgsz_deteccao=512,
            imgsz_classificacao=224,
            imgsz_ocr=416,
        )


class FormatoEDevicePipelineTests(unittest.TestCase):
    def test_resolver_caminho_modelo_formato(self):
        base_pt = "Models/V26/V26Medium/detection.pt"
        self.assertEqual(pipeline.resolver_caminho_modelo_formato(base_pt, None), base_pt)
        self.assertEqual(
            pipeline.resolver_caminho_modelo_formato(base_pt, "onnx"),
            "Models/V26/V26Medium/detection.onnx",
        )
        self.assertEqual(
            pipeline.resolver_caminho_modelo_formato(base_pt, "engine"),
            "Models/V26/V26Medium/detection.engine",
        )
        self.assertEqual(
            pipeline.resolver_caminho_modelo_formato(base_pt, "ncnn"),
            "Models/V26/V26Medium/detection_ncnn_model",
        )
        self.assertEqual(
            pipeline.resolver_caminho_modelo_formato(base_pt, "_ncnn_model"),
            "Models/V26/V26Medium/detection_ncnn_model",
        )
        self.assertEqual(
            pipeline.resolver_caminho_modelo_formato(base_pt, "pt"),
            base_pt,
        )
        self.assertEqual(
            pipeline.resolver_caminho_modelo_formato("Models/V26/V26Medium/detection_ncnn_model", "pt"),
            base_pt,
        )
        with self.assertRaises(ValueError):
            pipeline.resolver_caminho_modelo_formato(base_pt, "tflite")

    def test_processar_placa_aplica_formato_e_propaga_device(self):
        carregados = []
        chamadas_det = []
        chamadas_cls = []
        chamadas_ocr = []

        class FakeTensor:
            def __init__(self, arr):
                self._arr = np.array(arr, dtype=np.float32)

            def cpu(self):
                return self

            def numpy(self):
                return self._arr

            def __getitem__(self, item):
                return self._arr[item]

        class FakeBox:
            def __init__(self, cls_id, conf, xyxy):
                self.cls = [cls_id]
                self.conf = [conf]
                self.xyxy = [FakeTensor(xyxy)]

        def fake_det_model(img, **kwargs):
            chamadas_det.append(kwargs)
            return [
                SimpleNamespace(
                    names={0: "carro", 1: "placa"},
                    boxes=[
                        FakeBox(0, 0.95, [10, 10, 290, 290]),
                        FakeBox(1, 0.92, [50, 120, 250, 180]),
                    ],
                )
            ]

        def fake_cls_model(img, **kwargs):
            chamadas_cls.append(kwargs)
            return [
                SimpleNamespace(
                    names={0: "antigo", 1: "mercosul"},
                    probs=SimpleNamespace(top1=1, top1conf=0.99),
                )
            ]

        class FakeBoxes:
            def __init__(self, caixas):
                self._caixas = caixas
                self.xyxy = FakeTensor([box.xyxy[0].numpy() for box in caixas])
                self.cls = FakeTensor([box.cls[0] for box in caixas])

            def __len__(self):
                return len(self._caixas)

            def __iter__(self):
                return iter(self._caixas)

        def fake_ocr_model(img, **kwargs):
            chamadas_ocr.append(kwargs)
            chars = "RIZ0D33"
            nomes = {i: ch for i, ch in enumerate(chars)}
            caixas = [
                FakeBox(i, 0.95, [10 + i * 25, 10, 30 + i * 25, 50])
                for i in range(len(chars))
            ]
            return [SimpleNamespace(names=nomes, boxes=FakeBoxes(caixas))]

        def fake_loader(path, task="detect"):
            carregados.append((Path(path).name, task))
            if "detection" in Path(path).name:
                return fake_det_model
            if "classification" in Path(path).name:
                return fake_cls_model
            return fake_ocr_model

        with patch("pipeline.cv2.imread", return_value=np.zeros((300, 300, 3), dtype=np.uint8)), \
             patch("pipeline.carregar_modelo_com_cache", side_effect=fake_loader):
            resultado = pipeline.processar_placa(
                "fake.jpg",
                formato_modelo="ncnn",
                device="cpu",
                modo_embarcado=True,
            )

        self.assertEqual(
            carregados,
            [
                ("detection_ncnn_model", "detect"),
                ("classification_ncnn_model", "classify"),
                ("mercosur_ncnn_model", "detect"),
            ],
        )
        self.assertEqual(chamadas_det[0]["device"], "cpu")
        self.assertNotIn("imgsz", chamadas_det[0])
        self.assertEqual(chamadas_cls[0]["device"], "cpu")
        self.assertNotIn("imgsz", chamadas_cls[0])
        self.assertEqual(chamadas_ocr[0]["device"], "cpu")
        self.assertNotIn("imgsz", chamadas_ocr[0])
        self.assertIsNone(chamadas_ocr[0]["nms"])
        self.assertNotIn("end2end", chamadas_ocr[0])
        self.assertEqual(chamadas_ocr[0]["iou"], 0.25)
        self.assertEqual(resultado["placa"], "RIZ0D33")
        self.assertEqual(resultado["runtime"], {"formato_modelo": "_ncnn_model", "device": "cpu"})
        self.assertEqual(resultado["resolucoes"], {"deteccao": 640, "classificacao": 320, "ocr": 640})


class ResolucoesPipelineTests(unittest.TestCase):
    def _criar_mocks_pipeline(self):
        chamadas_det = []
        chamadas_cls = []
        chamadas_ocr = []

        class FakeTensor:
            def __init__(self, arr):
                self._arr = np.array(arr, dtype=np.float32)

            def cpu(self):
                return self

            def numpy(self):
                return self._arr

            def __getitem__(self, item):
                return self._arr[item]

        class FakeBox:
            def __init__(self, cls_id, conf, xyxy):
                self.cls = [cls_id]
                self.conf = [conf]
                self.xyxy = [FakeTensor(xyxy)]

        class FakeBoxes:
            def __init__(self, caixas):
                self._caixas = caixas
                self.xyxy = FakeTensor([box.xyxy[0].numpy() for box in caixas])
                self.cls = FakeTensor([box.cls[0] for box in caixas])

            def __len__(self):
                return len(self._caixas)

            def __iter__(self):
                return iter(self._caixas)

        def fake_det(img, **kwargs):
            chamadas_det.append(kwargs)
            return [
                SimpleNamespace(
                    names={0: "carro", 1: "placa"},
                    boxes=[
                        FakeBox(0, 0.95, [10, 10, 290, 290]),
                        FakeBox(1, 0.92, [50, 120, 250, 180]),
                    ],
                )
            ]

        def fake_cls(img, **kwargs):
            chamadas_cls.append(kwargs)
            return [
                SimpleNamespace(
                    names={0: "antigo", 1: "mercosul"},
                    probs=SimpleNamespace(top1=1, top1conf=0.99),
                )
            ]

        def fake_ocr(img, **kwargs):
            chamadas_ocr.append(kwargs)
            chars = "RIZ0D33"
            nomes = {i: ch for i, ch in enumerate(chars)}
            caixas = [
                FakeBox(i, 0.95, [10 + i * 25, 10, 30 + i * 25, 50])
                for i in range(len(chars))
            ]
            return [SimpleNamespace(names=nomes, boxes=FakeBoxes(caixas))]

        def fake_loader(path, task="detect"):
            nome = Path(path).name
            if "detection" in nome:
                return fake_det
            if "classification" in nome:
                return fake_cls
            return fake_ocr

        return chamadas_det, chamadas_cls, chamadas_ocr, fake_loader

    def test_propaga_resolucoes_customizadas_inclusive_fallback_hsv(self):
        chamadas_det, chamadas_cls, chamadas_ocr, fake_loader = self._criar_mocks_pipeline()

        with patch("pipeline.cv2.imread", return_value=np.zeros((300, 300, 3), dtype=np.uint8)), \
             patch("pipeline.carregar_modelo_com_cache", side_effect=fake_loader), \
             patch("pipeline.classificar_placa_por_cor", return_value=("antigo", 0.50, 2.0)):
            resultado = pipeline.processar_placa(
                "fake.jpg",
                usar_classificacao_cor=True,
                limiar_confianca_cor=0.80,
                modo_embarcado=True,
                imgsz_deteccao=512,
                imgsz_classificacao=160,
                imgsz_ocr=320,
            )

        self.assertEqual(chamadas_det[0]["imgsz"], 512)
        self.assertEqual(chamadas_cls[0]["imgsz"], 160)
        self.assertEqual(chamadas_ocr[0]["imgsz"], 320)
        self.assertEqual(
            resultado["resolucoes"],
            {"deteccao": 512, "classificacao": 160, "ocr": 320},
        )

    def test_rejeita_imgsz_invalido(self):
        for invalido in (0, -320, True, "640"):
            with self.subTest(invalido=invalido):
                with self.assertRaises(ValueError):
                    pipeline.processar_placa("fake.jpg", imgsz_ocr=invalido)
                with self.assertRaises(ValueError):
                    pipeline._validar_imgsz(invalido, "imgsz")


if __name__ == "__main__":
    unittest.main()
