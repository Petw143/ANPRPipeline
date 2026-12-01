"""Testes unitários para helpers e fluxo em lote de main.py (sem depender de Models/)."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import main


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


if __name__ == "__main__":
    unittest.main()
