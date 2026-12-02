"""Testes unitários offline para o experimento do ponto ótimo HSV (T6-04)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from Benchmark.experimentos.avaliar_limiar_hsv import (
    _normalizar_modelo_esperado,
    avaliar_grade_limiares,
    main,
)


class AvaliarLimiarHsvTests(unittest.TestCase):
    def test_normalizar_modelo_esperado_lida_com_lista_e_sinonimos(self):
        self.assertEqual(
            _normalizar_modelo_esperado({"modelo": ["mercosul", "mercosul"]}),
            "mercosul",
        )
        self.assertEqual(_normalizar_modelo_esperado({"modelo": "renavam"}), "antigo")
        self.assertEqual(_normalizar_modelo_esperado({"modelo": "piv"}), "mercosul")
        self.assertIsNone(_normalizar_modelo_esperado(None))

    def test_avaliar_grade_limiares_extremos_e_ponto_otimo(self):
        registros = [
            {
                "imagem": "1.jpg",
                "modelo_esperado": "mercosul",
                "det_ok": True,
                "tipo_cor": "mercosul",
                "conf_cor": 0.92,
                "tipo_yolo": "mercosul",
                "conf_yolo": 0.99,
                "cor_correta": True,
                "yolo_correto": True,
                "e2e_cor_ok": True,
                "regex_cor_valida": True,
                "e2e_yolo_ok": True,
                "regex_yolo_valida": True,
                "latencia_hsv_ms": 0.2,
                "latencia_yolo_ms": 10.0,
            },
            {
                "imagem": "2.jpg",
                "modelo_esperado": "mercosul",
                "det_ok": True,
                "tipo_cor": "antigo",
                "conf_cor": 0.72,
                "tipo_yolo": "mercosul",
                "conf_yolo": 0.95,
                "cor_correta": False,
                "yolo_correto": True,
                "e2e_cor_ok": False,
                "regex_cor_valida": False,
                "e2e_yolo_ok": True,
                "regex_yolo_valida": True,
                "latencia_hsv_ms": 0.2,
                "latencia_yolo_ms": 10.0,
            },
            {
                "imagem": "3.jpg",
                "modelo_esperado": "antigo",
                "det_ok": True,
                "tipo_cor": "antigo",
                "conf_cor": 0.88,
                "tipo_yolo": "antigo",
                "conf_yolo": 0.98,
                "cor_correta": True,
                "yolo_correto": True,
                "e2e_cor_ok": True,
                "regex_cor_valida": True,
                "e2e_yolo_ok": True,
                "regex_yolo_valida": True,
                "latencia_hsv_ms": 0.2,
                "latencia_yolo_ms": 10.0,
            },
            {
                "imagem": "4.jpg",
                "modelo_esperado": "antigo",
                "det_ok": False,
            },
        ]

        res = avaliar_grade_limiares(registros, [0.00, 0.80, 0.95, 1.01], preset="M-N-M-M")
        self.assertEqual(len(res), 4)

        puro_hsv, l80, l95, puro_yolo = res
        self.assertEqual(puro_hsv["det_ok"], 3)
        self.assertEqual(puro_hsv["hsv_aceitos_direto"], 3)
        self.assertEqual(puro_hsv["cls_ok"], 2)
        self.assertAlmostEqual(puro_hsv["cls_pct"], 66.67, places=2)
        self.assertAlmostEqual(puro_hsv["latencia_etapa2_media_ms"], 0.2, places=4)

        # Em 0.80: img 2 (conf 0.72) cai no fallback YOLO e recupera acerto (3/3 = 100%)
        self.assertEqual(l80["hsv_aceitos_direto"], 2)
        self.assertEqual(l80["hsv_fallback_yolo"], 1)
        self.assertEqual(l80["cls_ok"], 3)
        self.assertEqual(l80["cls_pct"], 100.0)
        self.assertEqual(l80["acuracia_e2e_ok"], 3)
        self.assertEqual(l80["acuracia_e2e_pct"], 75.0)
        self.assertAlmostEqual(l80["f1_macro_cls"], 100.0, places=2)
        self.assertTrue(l80["ponto_otimo"])

        # Em 0.95: todos os 3 fazem fallback, empatam em acurácia mas latência é maior
        self.assertEqual(l95["hsv_fallback_yolo"], 3)
        self.assertFalse(l95["ponto_otimo"])
        self.assertAlmostEqual(l95["latencia_etapa2_media_ms"], 10.2, places=4)

        # Em 1.01 (YOLO puro)
        self.assertEqual(puro_yolo["rotulo_ponto"], "yolo_puro")
        self.assertEqual(puro_yolo["cls_ok"], 3)
        self.assertAlmostEqual(puro_yolo["latencia_etapa2_media_ms"], 10.0, places=4)
        self.assertEqual(puro_yolo["reducao_latencia_etapa2_pct"], 0.0)

    def test_cli_dry_run(self):
        rc = main(["--dry-run", "--limite", "5"])
        self.assertEqual(rc, 0)

    def test_cli_fluxo_completo_mockado_gera_csv_e_metadados(self):
        amostra = [
            {
                "imagem": "1.jpg",
                "modelo_esperado": "mercosul",
                "det_ok": True,
                "tipo_cor": "mercosul",
                "conf_cor": 0.90,
                "pct_azul": 18.0,
                "tipo_yolo": "mercosul",
                "conf_yolo": 0.99,
                "cor_correta": True,
                "yolo_correto": True,
                "e2e_cor_ok": True,
                "regex_cor_valida": True,
                "e2e_yolo_ok": True,
                "regex_yolo_valida": True,
                "latencia_hsv_ms": 0.2,
                "latencia_yolo_ms": 9.5,
            }
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch(
                "Benchmark.experimentos.avaliar_limiar_hsv.coletar_dados_pareados_imagens",
                return_value=amostra,
            ):
                rc = main(
                    [
                        "--limite",
                        "1",
                        "--telemetria",
                        "off",
                        "--limiares",
                        "0.00,0.80,1.01",
                        "--saida-dir",
                        tmpdir,
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue((Path(tmpdir) / "sweep_limiar_hsv.csv").is_file())
            self.assertTrue((Path(tmpdir) / "distribuicao_hsv_por_imagem.csv").is_file())
            self.assertTrue((Path(tmpdir) / "metadados.json").is_file())


if __name__ == "__main__":
    unittest.main()
