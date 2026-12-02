import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import avaliar_pareto


class AvaliarParetoTests(unittest.TestCase):
    def test_resolver_caminhos_preset_valido_e_invalido(self):
        caminhos = avaliar_pareto.resolver_caminhos_preset("N-N-S-S", models_root="Models/V26", formato="pt")
        self.assertEqual(caminhos["detection"], "Models/V26/V26Nano/detection.pt")
        self.assertEqual(caminhos["classification"], "Models/V26/V26Nano/classification.pt")
        self.assertEqual(caminhos["mercosur"], "Models/V26/V26Small/mercosur.pt")
        self.assertEqual(caminhos["renavam"], "Models/V26/V26Small/renavam.pt")

        caminhos_ncnn = avaliar_pareto.resolver_caminhos_preset("M-N-M-M", models_root="Models/V26", formato="ncnn")
        self.assertEqual(caminhos_ncnn["detection"], "Models/V26/V26Medium/detection_ncnn_model")

        for invalido in ("M-N-M", "M-N-Z-M", ""):
            with self.subTest(invalido=invalido):
                with self.assertRaises(ValueError):
                    avaliar_pareto.resolver_caminhos_preset(invalido)

    def test_gerar_grade_experimentos_padrao_24_configs(self):
        grade = avaliar_pareto.gerar_grade_experimentos(
            avaliar_pareto.PRESETS_PADRAO,
            avaliar_pareto.MODOS_PADRAO,
            avaliar_pareto.IMGSZ_OCR_PADRAO,
        )
        self.assertEqual(len(grade), 24)
        self.assertEqual(grade[0]["preset"], "M-N-M-M")
        self.assertEqual(grade[-1]["preset"], "N-N-N-N")
        self.assertEqual(grade[-1]["imgsz_ocr"], 320)

        with self.assertRaises(ValueError):
            avaliar_pareto.gerar_grade_experimentos(["M-N-M-M"], ["invalido"], [640])

    def test_calcular_fronteira_pareto_identifica_pontos_nao_dominados(self):
        registros = [
            {"id": "A", "ocr_pct": 63.4, "latencia_media_ms": 620.0},  # fronteira (maior acurácia)
            {"id": "B", "ocr_pct": 61.0, "latencia_media_ms": 400.0},  # fronteira (equilíbrio)
            {"id": "C", "ocr_pct": 60.0, "latencia_media_ms": 500.0},  # dominado por B
            {"id": "D", "ocr_pct": 54.0, "latencia_media_ms": 180.0},  # fronteira (menor latência)
            {"id": "E", "ocr_pct": 54.0, "latencia_media_ms": 220.0},  # dominado por D (empate acc, pior latência)
        ]
        res = avaliar_pareto.calcular_fronteira_pareto(registros)
        mapa = {r["id"]: r["na_fronteira_pareto"] for r in res}
        self.assertEqual(mapa, {"A": True, "B": True, "C": False, "D": True, "E": False})

    def test_avaliar_configuracao_mockada_coleta_hsv_regex_e_classes(self):
        cfg = {
            "preset": "S-N-S-S",
            "modo_classificacao": "hsv",
            "imgsz_deteccao": 640,
            "imgsz_classificacao": 320,
            "imgsz_ocr": 416,
        }
        imagens = [Path("1.jpg"), Path("2.jpg")]
        rotulos = {
            "1.jpg": {"placa": "RIZ0D33", "modelo": "mercosul"},
            "2.jpg": {"placa": "OYV6433", "modelo": "antigo"},
        }

        respostas = {
            "1.jpg": {
                "placa": "RIZ0D33",
                "placa_bruta": "RIZ0D33",
                "tipo": "mercosul",
                "valida": True,
                "metodo_classificacao": "cor",
            },
            "2.jpg": {
                "placa": "OYV6433",
                "placa_bruta": "0YV6433",
                "tipo": "antigo",
                "valida": True,
                "metodo_classificacao": "modelo (fallback)",
            },
        }

        chamadas = []

        def fake_processar(imagem_path, **kwargs):
            nome = Path(imagem_path).name
            chamadas.append((nome, kwargs))
            return respostas[nome]

        with patch("scripts.avaliar_pareto.pipeline.processar_placa", side_effect=fake_processar):
            reg = avaliar_pareto.avaliar_configuracao(cfg, imagens, rotulos, models_root="Models/V26")

        # 1 warmup + 2 imagens avaliadas
        self.assertEqual(len(chamadas), 3)
        self.assertTrue(chamadas[1][1]["usar_classificacao_cor"])
        self.assertEqual(chamadas[1][1]["imgsz_ocr"], 416)
        self.assertEqual(reg["det_ok"], 2)
        self.assertEqual(reg["cls_ok"], 2)
        self.assertEqual(reg["hsv_aceitos_direto"], 1)
        self.assertEqual(reg["hsv_fallback_yolo"], 1)
        self.assertEqual(reg["hsv_direto_pct"], 50.0)
        self.assertEqual(reg["validas_regex"], 2)
        self.assertEqual(reg["passou_somente_por_regex"], 1)
        self.assertEqual(reg["ocr_ok"], 2)
        self.assertEqual(reg["mercosul_ok"], 1)
        self.assertEqual(reg["antigo_ok"], 1)

    def test_salvar_csv_pareto_e_cli_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "pareto.csv"
            registros = [
                {col: 1 for col in avaliar_pareto.COLUNAS_CSV},
            ]
            registros[0]["preset"] = "M-N-M-M"
            registros[0]["na_fronteira_pareto"] = True

            avaliar_pareto.salvar_csv_pareto(registros, csv_path)
            with csv_path.open("r", encoding="utf-8") as fp:
                linhas = list(csv.DictReader(fp))
            self.assertEqual(len(linhas), 1)
            self.assertEqual(linhas[0]["preset"], "M-N-M-M")

        codigo = avaliar_pareto.main(["--dry-run"])
        self.assertEqual(codigo, 0)


if __name__ == "__main__":
    unittest.main()
